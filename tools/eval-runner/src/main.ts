/**
 * LitSearch ablation runs (doc 08 §4). Usually driven by `uv run rpde eval litsearch`.
 *
 *   tsx src/main.ts prepare [--in out/sample]
 *       parse every query with the production parser → eval/queries.jsonl
 *       (the pipeline then embeds `dense_text` on the GPU → eval/query-vectors.f32.npy)
 *   tsx src/main.ts run [--in out/sample] [--site out/sample/site] [--production-only]
 *       every row → eval/runs/<row>.tsv (qid, doc, rank, score; top 100) + eval/runs.json
 */
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { HotSet, openIndex, PaperReader } from "@rpde/index-access";
import { computeImpacts, DEFAULT_LEXICAL } from "@rpde/index-builder/lexical";
import { loadSample, type SampleDoc } from "@rpde/index-builder/load";
import { type LexTerm, plan as makePlan, type Plan } from "@rpde/query-parser";
import { AccumulatorPool, expandByCitations, MAX_SEEDS } from "@rpde/search";
import { analyze, identityStem, sStem, type Token } from "@rpde/tokenizer";
import { dirSource, parseNpyF32 } from "./disk.js";
import { ExactLexical, type Ranked } from "./exact.js";
import { ExpansionStats, withExpansion } from "./expansion.js";
import { loadStatic } from "./ltr.js";
import { ltrOrder, servedPrior } from "./ltr-order.js";
import { quickSearch } from "./quick.js";

const REPO = resolve(import.meta.dirname, "../../..");
export const TOP = 100;

export interface EvalQueryIn {
  readonly qid: number;
  readonly query_set: string;
  readonly query: string;
  readonly specificity: number;
  readonly quality: number;
  readonly gold_doc_ids: readonly number[];
}

export interface PreparedQuery {
  readonly qid: number;
  readonly query_set: string;
  readonly specificity: number;
  readonly quality: number;
  readonly query: string;
  readonly gold: readonly number[];
  readonly class: Plan["class"];
  readonly dense_text: string;
  readonly lex_terms: readonly LexTerm[];
  readonly weights: Plan["weights"];
}

export function prepareQuery(q: EvalQueryIn): PreparedQuery {
  const p = makePlan(q.query);
  return {
    qid: q.qid,
    query_set: q.query_set,
    specificity: q.specificity,
    quality: q.quality,
    query: q.query,
    gold: q.gold_doc_ids,
    class: p.class,
    dense_text: p.denseText,
    lex_terms: p.lexTerms,
    weights: p.weights,
  };
}

/** Tokenizer ablation analyzers (doc 08 §4, plan step 2.6). T0 is production. */
const noBigrams =
  (stemmer?: (w: string) => string) =>
  (text: string): Token[] =>
    analyze(text, stemmer ? { stemmer } : {}).filter((t) => t.kind !== "bigram");
export const TOKENIZER_VARIANTS = {
  T0: { label: "Porter2 (Snowball) + bigrams (production)", analyzer: (t: string) => analyze(t) },
  T1: { label: "Porter2, no bigrams", analyzer: noBigrams() },
  T2: { label: "S-stemmer (Harman 1991), no bigrams", analyzer: noBigrams(sStem) },
  T3: { label: "no stemming, no bigrams", analyzer: noBigrams(identityStem) },
} as const;

/** Query terms for an ablation analyzer: every distinct term, no cap (same for all rows). */
function variantTerms(analyzer: (t: string) => readonly Token[], text: string): LexTerm[] {
  return [...new Set(analyzer(text).map((t) => t.term))].map((term) => ({
    term,
    titleOnly: false,
  }));
}

class RunWriter {
  private readonly lines: string[] = [];
  constructor(readonly name: string) {}
  add(qid: number, ids: ArrayLike<number>, scores: ArrayLike<number>): void {
    const n = Math.min(TOP, ids.length);
    for (let r = 0; r < n; r++)
      this.lines.push(`${qid}\t${ids[r]}\t${r + 1}\t${Number(scores[r]).toPrecision(9)}`);
  }
  addRanked(qid: number, r: Ranked): void {
    this.add(qid, r.ids, r.scores);
  }
  async write(dir: string): Promise<void> {
    await writeFile(join(dir, `${this.name}.tsv`), `${this.lines.join("\n")}\n`);
  }
}

const pct = (xs: readonly number[], q: number): number => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length === 0 ? 0 : (s[Math.floor(q * (s.length - 1))] as number);
};
const dist = (xs: readonly number[]) => ({
  p50: pct(xs, 0.5),
  p99: pct(xs, 0.99),
  max: pct(xs, 1),
});

async function prepare(inDir: string): Promise<void> {
  const queries = JSON.parse(
    await readFile(join(inDir, "litsearch-queries.json"), "utf8"),
  ) as EvalQueryIn[];
  const out = join(inDir, "eval");
  await mkdir(out, { recursive: true });
  const lines = queries.map((q) => JSON.stringify(prepareQuery(q)));
  await writeFile(join(out, "queries.jsonl"), `${lines.join("\n")}\n`);
  console.log(`prepared ${lines.length} queries → ${join(out, "queries.jsonl")}`);
}

/** The exact references (A, A1, A2) and the tokenizer ablation; every posting in memory. */
async function exactRows(
  inDir: string,
  runsDir: string,
  queries: readonly PreparedQuery[],
  plans: ReadonlyMap<number, Plan>,
): Promise<void> {
  const { docs } = await loadSample(inDir);
  const t0 = performance.now();
  const table = computeImpacts(docs as readonly SampleDoc[], DEFAULT_LEXICAL);
  console.log(
    `impacts: ${table.docs.length} postings in ${((performance.now() - t0) / 1e3).toFixed(1)} s`,
  );
  const exact = new ExactLexical(table, DEFAULT_LEXICAL);
  const rows = { A: new RunWriter("A"), A1: new RunWriter("A1"), A2: new RunWriter("A2") };
  for (const q of queries) {
    const terms = (plans.get(q.qid) as Plan).lexTerms;
    rows.A.addRanked(q.qid, exact.search(terms, "float", TOP));
    rows.A1.addRanked(q.qid, exact.search(terms, "u8", TOP));
    rows.A2.addRanked(q.qid, exact.search(terms, "pruned", TOP));
  }
  for (const x of Object.values(rows)) await x.write(runsDir);

  // ---- tokenizer ablation (T0–T3): exact float BM25F, all distinct query terms --------------
  for (const [name, v] of Object.entries(TOKENIZER_VARIANTS)) {
    const t = performance.now();
    const tab = computeImpacts(docs as readonly SampleDoc[], DEFAULT_LEXICAL, v.analyzer);
    const ex = new ExactLexical(tab, DEFAULT_LEXICAL);
    const writer = new RunWriter(name);
    for (const q of queries)
      writer.addRanked(q.qid, ex.search(variantTerms(v.analyzer, q.query), "float", TOP));
    await writer.write(runsDir);
    console.log(
      `${name} (${v.label}): ${tab.terms.length} terms, ${((performance.now() - t) / 1e3).toFixed(1)} s`,
    );
  }
}

/** Rows that need the learned ranker. */
const LTR_ROWS: readonly string[] = ["E", "F"];

async function run(inDir: string, siteDir: string, productionOnly: boolean): Promise<void> {
  const evalDir = join(inDir, "eval");
  const runsDir = join(evalDir, "runs");
  await mkdir(runsDir, { recursive: true });
  const queries = (await readFile(join(evalDir, "queries.jsonl"), "utf8"))
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l) => JSON.parse(l) as PreparedQuery);
  const vectors = parseNpyF32(
    new Uint8Array(await readFile(join(evalDir, "query-vectors.f32.npy"))),
  );
  if (vectors.rows !== queries.length) {
    throw new Error(`query-vectors has ${vectors.rows} rows for ${queries.length} queries`);
  }

  // ---- production engines over the built files (A3, B1, C) ------------------------------
  const source = dirSource(siteDir);
  const handle = await openIndex(source);
  const hot = new HotSet(handle, source);
  await hot.prepare();
  if (vectors.cols !== handle.manifest.vector.dim) {
    throw new Error(
      `query vectors are ${vectors.cols}-d, the index is ${handle.manifest.vector.dim}-d`,
    );
  }
  const plans = new Map(queries.map((q) => [q.qid, makePlan(q.query)]));
  // Row E (the learned ranker) when the index carries one.
  const model = await hot.loadModel();
  const prior = await servedPrior(hot);
  const lookup = model === null ? null : await loadStatic(handle, source);
  const w = {
    A3: new RunWriter("A3"),
    B1: new RunWriter("B1"),
    C: new RunWriter("C"),
    C0: new RunWriter("C0"),
    E: new RunWriter("E"),
    F: new RunWriter("F"),
  };
  const graph = new PaperReader(handle, source);
  const expansion = new ExpansionStats();
  const reads: number[] = [];
  const bytes: number[] = [];
  const ms: number[] = [];
  const pool = new AccumulatorPool();
  let partial = 0;
  let earlyStops = 0;
  // Warm the JIT and the OS file cache, so timings measure the engines, not the first reads.
  for (const q of queries.slice(0, 20)) {
    await quickSearch(source, handle, hot, plans.get(q.qid) as Plan, vectors.row(0), pool);
  }
  for (const [i, q] of queries.entries()) {
    const r = await quickSearch(
      source,
      handle,
      hot,
      plans.get(q.qid) as Plan,
      vectors.row(i),
      pool,
    );
    if (r.lex) w.A3.add(q.qid, r.lex.ids, r.lex.scores);
    if (r.dense) w.B1.add(q.qid, r.dense.ids, r.dense.scores);
    w.C.add(
      q.qid,
      r.fused.map((e) => e.id),
      r.fused.map((e) => e.score),
    );
    w.C0.add(
      q.qid,
      r.fusedNoDiv.map((e) => e.id),
      r.fusedNoDiv.map((e) => e.score),
    );
    if (model !== null && lookup !== null) {
      const order = ltrOrder(
        model,
        plans.get(q.qid) as Plan,
        r,
        handle.manifest.corpus.n_docs,
        lookup,
        prior,
      );
      // Ranks carry the order; the score column is the reversed rank (the TSV wants one).
      w.E.add(
        q.qid,
        order.map((e) => e.id),
        order.map((_, k) => order.length - k),
      );
      const ids = order.map((e) => e.id);
      const added = await expandByCitations(ids.slice(0, MAX_SEEDS), graph);
      const deep = withExpansion(
        ids,
        added.map((e) => e.doc),
      );
      w.F.add(
        q.qid,
        deep,
        deep.map((_, k) => deep.length - k),
      );
      expansion.add(
        ids,
        added.map((e) => e.doc),
        q.gold,
      );
    }
    reads.push(r.reads);
    bytes.push(r.bytes);
    ms.push(r.ms);
    if (r.partial) partial++;
    if (r.lex?.stats.earlyStop) earlyStops++;
  }
  for (const [name, x] of Object.entries(w)) {
    if (!LTR_ROWS.includes(name) || model !== null) await x.write(runsDir);
  }
  if (model === null) {
    // A row E from an earlier index must not be reported against this one.
    for (const name of LTR_ROWS) await rm(join(runsDir, `${name}.tsv`), { force: true });
    console.log("no learned ranker in this index: rows E and F skipped");
  }
  console.log(
    `production rows: reads p99 ${pct(reads, 0.99)}, bytes p99 ${(pct(bytes, 0.99) / 1024).toFixed(0)} KB, ` +
      `total p50 ${pct(ms, 0.5).toFixed(1)} ms, partial ${partial}, early stops ${earlyStops}`,
  );

  if (!productionOnly) await exactRows(inDir, runsDir, queries, plans);

  const summary = {
    index_version: handle.v,
    n_docs: handle.manifest.corpus.n_docs,
    n_queries: queries.length,
    top: TOP,
    production: {
      reads: dist(reads),
      bytes: dist(bytes),
      ms_node: { total: dist(ms) },
      partial,
      lexical_early_stops: earlyStops,
    },
    ...(model === null ? {} : { expansion: expansion.summary() }),
    ...(productionOnly
      ? {}
      : {
          tokenizer_variants: Object.fromEntries(
            Object.entries(TOKENIZER_VARIANTS).map(([k, v]) => [k, v.label]),
          ),
        }),
  };
  await writeFile(join(evalDir, "runs.json"), `${JSON.stringify(summary, null, 1)}\n`);
  console.log(`runs → ${runsDir}`);
}

async function main(): Promise<void> {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: {
      in: { type: "string", default: join(REPO, "out/sample") },
      site: { type: "string" },
      // Skip the in-memory references (A, A1, A2, T0–T3): they do not fit the full corpus.
      "production-only": { type: "boolean", default: false },
    },
  });
  const inDir = resolve(values.in);
  const cmd = positionals[0];
  if (cmd === "prepare") await prepare(inDir);
  else if (cmd === "run")
    await run(inDir, resolve(values.site ?? join(inDir, "site")), values["production-only"]);
  else throw new Error("usage: main.ts prepare|run [--in dir] [--site dir]");
}

if (process.argv[1]?.endsWith("main.ts")) {
  main().catch((e: unknown) => {
    console.error(e);
    process.exit(1);
  });
}
