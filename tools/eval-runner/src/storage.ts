/**
 * Storage-engine experiments (doc 08 §6). Each changes one design choice and measures quality
 * on LitSearch against size, reads or work; nothing here changes the served index.
 *
 *   pnpm --filter @rpde/eval-runner storage quantisation|pruning|early-stop|order|blocks|packs|heads|probes
 *
 * Experiments that need another index use the 98,821-paper sample; those that only read the
 * served index in another way use the full one. The report file says which.
 */
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { type AssetSource, BudgetedSource, HotSet, openIndex } from "@rpde/index-access";
import { computeImpacts, DEFAULT_LEXICAL, type LexicalParams } from "@rpde/index-builder/lexical";
import { LexicalBuilder } from "@rpde/index-builder/lexical-build";
import { openCorpus, type SampleDoc } from "@rpde/index-builder/load";
import { MemorySpill } from "@rpde/index-builder/spill";
import { toCard, toDocRecord } from "@rpde/index-builder/stores";
import { BLOCK_DOCS, HEADER_BYTES, paths, writeCardBlock, writeDocBlock } from "@rpde/index-format";
import type { RankedList } from "@rpde/ranking";
import { AccumulatorPool, BROWSER_BUDGET, fuse, searchDense, searchLexical } from "@rpde/search";
import { dirSource, type Matrix, parseNpyF32 } from "./disk.js";
import { ExactLexical } from "./exact.js";
import type { PreparedQuery } from "./main.js";
import {
  mean,
  pairedInterval,
  postingBytes,
  pruned,
  quantile,
  quantised,
  score,
  shuffled,
} from "./storage-lib.js";

const REPO = resolve(import.meta.dirname, "../../..");
const SAMPLE = join(REPO, "out/sample");
const FULL = join(REPO, "out/full");
const FULL_PAPERS = 1_044_636;
const MB = 1024 * 1024;
const round = (x: number, d = 4): number => Number(x.toFixed(d));

async function loadQueries(dir: string): Promise<{ queries: PreparedQuery[]; vectors: Matrix }> {
  const text = await readFile(join(dir, "eval/queries.jsonl"), "utf8");
  return {
    queries: text
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l) as PreparedQuery),
    vectors: parseNpyF32(new Uint8Array(await readFile(join(dir, "eval/query-vectors.f32.npy")))),
  };
}

async function sampleDocs(): Promise<SampleDoc[]> {
  const docs: SampleDoc[] = [];
  for await (const d of (await openCorpus(SAMPLE)).docs()) docs.push(d);
  return docs;
}

interface Quality {
  readonly r20: number[];
  readonly ndcg10: number[];
}
const evaluate = (
  queries: readonly PreparedQuery[],
  run: (q: PreparedQuery) => ArrayLike<number>,
) => {
  const out: Quality = { r20: [], ndcg10: [] };
  for (const q of queries) {
    const s = score(run(q), new Set(q.gold));
    out.r20.push(s.r20);
    out.ndcg10.push(s.ndcg10);
  }
  return out;
};
/** Quality of one row, and its nDCG@10 difference from the reference row with a 95% interval. */
const quality = (x: Quality, reference: Quality) => ({
  r20: round(mean(x.r20)),
  ndcg10: round(mean(x.ndcg10)),
  ndcg10_diff: round(mean(x.ndcg10) - mean(reference.ndcg10)),
  ndcg10_diff_95: pairedInterval(x.ndcg10, reference.ndcg10).map((v) => round(v)),
});

/** Impact precision: 6, 8 or 10 bits a posting against floating point, every posting scored. */
async function quantisation() {
  const { queries } = await loadQueries(SAMPLE);
  const table = computeImpacts(await sampleDocs());
  const run = (impact: Float32Array) => {
    const engine = new ExactLexical({ ...table, impact }, DEFAULT_LEXICAL);
    return evaluate(queries, (q) => engine.search(q.lex_terms, "float", 20).ids);
  };
  const exact = run(table.impact);
  const rows = [6, 8, 10].map((bits) => {
    const level = quantised(table, bits);
    const size = postingBytes(table, level);
    return {
      bits,
      ...quality(run(level), exact),
      mb: round(size.bytes / MB, 1),
      segments: size.segments,
      bits_per_posting: round((size.bytes * 8) / table.docs.length, 2),
    };
  });
  return {
    index: "sample",
    postings: table.docs.length,
    float: { r20: round(mean(exact.r20)), ndcg10: round(mean(exact.ndcg10)) },
    rows,
  };
}

/** Static pruning: how many postings of very common words are kept. */
async function pruning() {
  const { queries } = await loadQueries(SAMPLE);
  const table = computeImpacts(await sampleDocs());
  const run = (t: typeof table) => {
    const engine = new ExactLexical(t, DEFAULT_LEXICAL);
    let scored = 0;
    const x = evaluate(queries, (q) => {
      for (const l of q.lex_terms) {
        const id = t.termId.get(l.term);
        if (id !== undefined) scored += (t.offsets[id + 1] as number) - (t.offsets[id] as number);
      }
      return engine.search(q.lex_terms, "u8", 20).ids;
    });
    return { x, scored: scored / queries.length };
  };
  const all = run(table);
  const rows = [];
  for (const [threshold, keep] of [
    [Number.POSITIVE_INFINITY, 0],
    [50_000, 20_000],
    [20_000, 20_000],
    [20_000, 5_000],
    [5_000, 5_000],
    [5_000, 1_000],
  ] as const) {
    const t = pruned(table, threshold, keep);
    const r = run(t);
    rows.push({
      threshold: Number.isFinite(threshold) ? threshold : null,
      keep: Number.isFinite(threshold) ? keep : null,
      ...quality(r.x, all.x),
      postings: t.docs.length,
      mb: round(postingBytes(t, t.quantized).bytes / MB, 1),
      postings_per_search: Math.round(r.scored),
    });
  }
  return { index: "sample", production: { threshold: 20_000, keep: 20_000 }, rows };
}

/** One search over a built index with the browser's budget and some of it changed. */
async function engine(dir: string, site: string, overlay?: AssetSource, packs?: number) {
  const { queries, vectors } = await loadQueries(dir);
  const disk = dirSource(join(dir, site));
  const cache = new Map<string, Promise<Uint8Array | null>>();
  const base: AssetSource = {
    async get(path) {
      const own = (await overlay?.get(path)) ?? null;
      if (own !== null) return own;
      if (!cache.has(path)) cache.set(path, disk.get(path));
      return (await cache.get(path))?.slice() ?? null;
    },
  };
  let handle = await openIndex(base);
  if (packs !== undefined) {
    const m = handle.manifest;
    handle = { ...handle, manifest: { ...m, lexical: { ...m.lexical, n_packs: packs } } };
  }
  const hot = new HotSet(handle, base);
  await hot.prepare();
  const pool = new AccumulatorPool();
  const b = BROWSER_BUDGET;
  return {
    queries,
    async run(o: { work?: number; probes?: number; dense?: boolean }) {
      const x: Quality = { r20: [], ndcg10: [] };
      const cost = { postings: [], reads: [], kb: [], ms: [] } as Record<string, number[]>;
      const tops: number[][] = [];
      let stopped = 0;
      for (const [i, q] of queries.entries()) {
        const src = new BudgetedSource(base, { maxReads: 1000, maxBytes: 100 * MB });
        const acc = pool.acquire();
        const terms = q.lex_terms.slice(0, b.maxTerms);
        const t0 = performance.now();
        const lex =
          terms.length === 0
            ? null
            : await searchLexical(src, handle, terms, {
                k: b.lexK,
                workBudget: o.work ?? b.workBudget,
                maxTails: b.maxTails,
                accumulator: acc,
              });
        const ms = performance.now() - t0;
        pool.release(acc);
        const lists: RankedList[] = [];
        if (lex !== null) lists.push({ name: "lex", ids: [...lex.ids], weight: q.weights.lexical });
        if (o.dense !== false) {
          const fixed = o.probes === undefined ? {} : { minProbes: o.probes, maxProbes: o.probes };
          const dense = await searchDense(src, handle, hot.centroids, vectors.row(i), {
            maxProbes: b.denseProbes ?? 24,
            maxReads: 100,
            maxBytes: o.probes === undefined ? b.denseBytes : 100 * MB,
            ...(o.probes === undefined && b.denseSlack !== undefined
              ? { slack: b.denseSlack }
              : {}),
            ...fixed,
            top: b.denseTop,
          });
          lists.push({ name: "dense", ids: [...dense.ids], weight: q.weights.dense });
        }
        const top = fuse(lists, []).map((e) => e.id);
        const s = score(top, new Set(q.gold));
        x.r20.push(s.r20);
        x.ndcg10.push(s.ndcg10);
        tops.push(top.slice(0, 20));
        cost.postings?.push(lex?.stats.postings ?? 0);
        cost.reads?.push(src.reads);
        cost.kb?.push(src.bytes / 1024);
        cost.ms?.push(ms);
        if (lex?.stats.budgetExhausted) stopped++;
      }
      return {
        x,
        tops,
        cost: {
          postings_mean: Math.round(mean(cost.postings ?? [])),
          reads_mean: round(mean(cost.reads ?? []), 1),
          kb_mean: Math.round(mean(cost.kb ?? [])),
          kb_p99: Math.round(quantile(cost.kb ?? [], 0.99)),
          lexical_ms_p50: round(quantile(cost.ms ?? [], 0.5), 2),
          lexical_ms_p99: round(quantile(cost.ms ?? [], 0.99), 2),
          stopped_by_budget: round(stopped / queries.length, 3),
        },
      };
    },
  };
}

/** Early termination: how many postings a search may score before it stops. */
async function earlyStop() {
  const e = await engine(FULL, "site");
  await e.run({ dense: false }); // file cache and JIT
  const all = await e.run({ work: 100_000_000, dense: false });
  const rows = [];
  for (const work of [5_000, 10_000, 25_000, 50_000, 100_000, 200_000, 400_000, 100_000_000]) {
    const lexical = await e.run({ work, dense: false });
    const { kb_mean, kb_p99, reads_mean, ...cost } = lexical.cost;
    rows.push({
      budget: work === 100_000_000 ? null : work,
      ...quality(lexical.x, all.x),
      ...cost,
    });
  }
  return { index: "full", ranking: "keyword search only", production: 200_000, rows };
}

/** Paper order: posting size, and how many card files one page of 20 results touches. */
async function order() {
  const docs = await sampleDocs();
  const table = computeImpacts(docs);
  const n = docs.length;
  const byYear = new Uint32Array(n);
  docs
    .map((d, i) => [d.year, i] as const)
    .sort((a, b) => a[0] - b[0] || a[1] - b[1])
    .forEach(([, d], at) => {
      byYear[d] = at;
    });
  const orders = { topic: undefined, year: byYear, random: shuffled(n, 58) };
  const e = await engine(FULL, "site");
  const { tops } = await e.run({});
  const anyOrder = shuffled(FULL_PAPERS, 58);
  const blocks = (id: (d: number) => number) =>
    round(mean(tops.map((t) => new Set(t.map((d) => id(d) >> 9)).size)), 2);
  return {
    postings_index: "sample",
    pages_index: "full",
    production: "topic (papers of one vector cluster together, newest first)",
    postings: Object.entries(orders).map(([name, id]) => {
      const { bytes } = postingBytes(table, table.quantized, id);
      return {
        order: name,
        mb: round(bytes / MB, 1),
        bits_per_posting: round((bytes * 8) / table.docs.length, 2),
      };
    }),
    card_files_per_result_page: {
      topic: blocks((d) => d),
      random: blocks((d) => anyOrder[d] as number),
    },
  };
}

/** Bytes of one block. The format stops at 512 records; a larger one would save the headers. */
function stored(docs: readonly SampleDoc[], write: (d: readonly SampleDoc[]) => Uint8Array) {
  let bytes = HEADER_BYTES;
  for (let i = 0; i < docs.length; i += BLOCK_DOCS)
    bytes += write(docs.slice(i, i + BLOCK_DOCS)).length - HEADER_BYTES;
  return bytes;
}

/** Block size of the paper stores: bytes for one page against the number of files. */
async function blocks() {
  const docs = await sampleDocs();
  const e = await engine(FULL, "site");
  const { tops } = await e.run({});
  const rows = [256, 512, 1024].map((size) => {
    const bytes = { card: 0, doc: 0 };
    let n = 0;
    for (let i = 0; i < docs.length; i += size, n++) {
      const part = docs.slice(i, i + size);
      bytes.card += stored(part, (p) => writeCardBlock(p.map(toCard)));
      bytes.doc += stored(part, (p) => writeDocBlock(p.map(toDocRecord)));
    }
    const cards = mean(tops.map((t) => new Set(t.map((d) => Math.floor(d / size))).size));
    return {
      papers_per_file: size,
      paper_page_kb: Math.round(bytes.doc / n / 1024),
      result_page_files: round(cards, 1),
      result_page_kb: Math.round((cards * bytes.card) / n / 1024),
      // Cards, papers and citation graph are three stores with the same blocks.
      files_at_1m: 3 * Math.ceil(FULL_PAPERS / size),
      mb_sample: round((bytes.card + bytes.doc) / MB, 1),
    };
  });
  return { sizes_index: "sample", pages_index: "full", production: 512, file_limit: 20_000, rows };
}

/** Rebuilds the word index of the sample with other parameters and searches it. */
async function lexicalVariants(variants: readonly Partial<LexicalParams>[]) {
  const rows = [];
  let reference: Quality | null = null;
  for (const change of variants) {
    const files = new Map<string, Uint8Array>();
    const site = await openIndex(dirSource(join(SAMPLE, "site-v5")));
    const builder = new LexicalBuilder({ ...DEFAULT_LEXICAL, ...change }, new MemorySpill());
    for await (const d of (await openCorpus(SAMPLE)).docs()) builder.add(d);
    const stats = builder.finish({
      pack: (i, b) => files.set(paths.pack(site.v, i), b.slice()),
      tail: (i, b) => files.set(paths.tail(site.v, i), b.slice()),
    });
    const overlay = { get: async (p: string) => files.get(p)?.slice() ?? null };
    const e = await engine(SAMPLE, "site-v5", overlay, stats.nPacks);
    const r = await e.run({ dense: false });
    reference ??= r.x; // production comes first
    rows.push({
      ...change,
      files: files.size,
      mb: round([...files.values()].reduce((s, b) => s + b.length, 0) / MB, 1),
      ...quality(r.x, reference),
      ...r.cost,
    });
    console.log(JSON.stringify(rows.at(-1)));
  }
  return { index: "sample", ranking: "keyword search only", rows };
}
const packs = () => lexicalVariants([96, 32, 64].map((kb) => ({ packP99Bytes: kb * 1024 })));
const heads = () => lexicalVariants([8, 4, 16].map((kb) => ({ headCapBytes: kb * 1024 })));

/** How many vector clusters a search opens. */
async function probes() {
  const e = await engine(FULL, "site");
  const served = await e.run({});
  const row = (r: typeof served) => {
    const { reads_mean, kb_mean, kb_p99 } = r.cost;
    return { ...quality(r.x, served.x), reads_mean, kb_mean, kb_p99 };
  };
  const rows = [];
  for (const n of [4, 6, 8, 10, 16, 24, 32])
    rows.push({ clusters: n, ...row(await e.run({ probes: n })) });
  return {
    index: "full",
    served: { clusters: "up to 24, by distance (ADR-048)", ...row(served) },
    rows,
  };
}

const EXPERIMENTS: Record<string, () => Promise<object>> = {
  quantisation,
  pruning,
  "early-stop": earlyStop,
  order,
  blocks,
  packs,
  heads,
  probes,
};
for (const name of process.argv.slice(2)) {
  const run = EXPERIMENTS[name];
  if (run === undefined) throw new Error(`one of: ${Object.keys(EXPERIMENTS).join(", ")}`);
  const t0 = performance.now();
  const result = { experiment: name, benchmark: "LitSearch, 597 questions", ...(await run()) };
  await writeFile(
    join(REPO, `docs/results/storage-${name}.json`),
    `${JSON.stringify(result, null, 1)}\n`,
  );
  console.log(name, `${((performance.now() - t0) / 1000).toFixed(0)} s`, JSON.stringify(result));
}
