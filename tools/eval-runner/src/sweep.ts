/**
 * Serving-budget sweep (Phase 2 exit diagnosis): LitSearch quality vs per-search work for
 * candidate settings of the served `mode=quick` path. Each row changes one knob from the
 * production defaults; the cost columns are what the Worker pays on Cloudflare (bytes
 * received, postings scored) plus compute time on this PC.
 *
 *   tsx src/sweep.ts [--in out/sample]
 *
 * Metrics match `rpde eval litsearch` (binary gains, mean over queries). LitSearch is
 * test-only: a setting chosen here must be reported as tuned on it (doc 08 §2).
 */
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { type AssetSource, BudgetedSource, HotSet, openIndex } from "@rpde/index-access";
import type { RankedList } from "@rpde/ranking";
import { AccumulatorPool, fuse, packPaths, searchDense, searchLexical } from "@rpde/search";
import { dirSource, parseNpyF32 } from "./disk.js";
import type { PreparedQuery } from "./main.js";

export interface Knobs {
  readonly maxTerms: number;
  readonly workBudget: number;
  readonly maxTails: number;
  readonly lexK: number;
  readonly denseBytes: number;
  readonly waveReads: number;
}

export const PRODUCTION: Knobs = {
  maxTerms: 12,
  workBudget: 200_000,
  maxTails: 2,
  lexK: 300,
  denseBytes: 750 * 1024,
  waveReads: 20,
};

const ROWS: Record<string, Partial<Knobs>> = {
  production: {},
  "tails 0": { maxTails: 0 },
  "terms 8": { maxTerms: 8 },
  "terms 6": { maxTerms: 6 },
  "work 30k": { workBudget: 30_000 },
  "work 15k": { workBudget: 15_000 },
  "lexK 100": { lexK: 100 },
  "dense 400KB": { denseBytes: 400 * 1024 },
  "dense 250KB": { denseBytes: 250 * 1024 },
  "terms 8, tails 0, work 30k": { maxTerms: 8, maxTails: 0, workBudget: 30_000 },
  "terms 8, tails 0, work 30k, dense 400KB": {
    maxTerms: 8,
    maxTails: 0,
    workBudget: 30_000,
    denseBytes: 400 * 1024,
  },
  "terms 6, tails 0, work 20k, dense 400KB": {
    maxTerms: 6,
    maxTails: 0,
    workBudget: 20_000,
    denseBytes: 400 * 1024,
  },
};

function memoized(inner: AssetSource): AssetSource {
  const cache = new Map<string, Uint8Array | null>();
  return {
    async get(path) {
      if (!cache.has(path)) cache.set(path, await inner.get(path));
      const b = cache.get(path) ?? null;
      return b === null ? null : b.slice();
    },
  };
}

const pct = (xs: readonly number[], q: number): number => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(q * (s.length - 1))] as number;
};

async function main(): Promise<void> {
  const { values } = parseArgs({ options: { in: { type: "string", default: "out/sample" } } });
  const inDir = resolve(resolve(import.meta.dirname, "../../.."), values.in);
  const queries = (await readFile(join(inDir, "eval", "queries.jsonl"), "utf8"))
    .trim()
    .split("\n")
    .map((l) => JSON.parse(l) as PreparedQuery);
  const vectors = parseNpyF32(
    new Uint8Array(await readFile(join(inDir, "eval", "query-vectors.f32.npy"))),
  );
  const base = memoized(dirSource(join(inDir, "site")));
  const handle = await openIndex(base);
  const hot = new HotSet(handle, base);
  await hot.prepare();
  const pool = new AccumulatorPool();

  const runRow = async (k: Knobs) => {
    const r20: number[] = [];
    const ndcg: number[] = [];
    const bytes: number[] = [];
    const postings: number[] = [];
    const ms: number[] = [];
    for (const [i, q] of queries.entries()) {
      const t0 = performance.now();
      const src = new BudgetedSource(base);
      const terms = q.lex_terms.slice(0, k.maxTerms);
      const packCount = packPaths(
        handle,
        terms.map((t) => t.term),
      ).length;
      const acc = pool.acquire();
      const [lex, dense] = await Promise.all([
        terms.length === 0
          ? null
          : searchLexical(src, handle, terms, {
              k: k.lexK,
              workBudget: k.workBudget,
              maxTails: k.maxTails,
              accumulator: acc,
            }),
        searchDense(src, handle, hot.centroids, vectors.row(i), {
          maxReads: Math.max(0, k.waveReads - packCount),
          maxBytes: k.denseBytes,
        }),
      ]);
      pool.release(acc);
      const lists: RankedList[] = [];
      if (lex !== null) lists.push({ name: "lex", ids: [...lex.ids], weight: q.weights.lexical });
      lists.push({ name: "dense", ids: [...dense.ids], weight: q.weights.dense });
      const ranked = fuse(lists, []).map((e) => e.id);
      ms.push(performance.now() - t0);
      bytes.push(src.bytes);
      postings.push(lex?.stats.postings ?? 0);
      const gold = new Set(q.gold);
      r20.push(ranked.slice(0, 20).filter((d) => gold.has(d)).length / gold.size);
      let dcg = 0;
      ranked.slice(0, 10).forEach((d, r) => {
        if (gold.has(d)) dcg += 1 / Math.log2(r + 2);
      });
      let ideal = 0;
      for (let r = 0; r < Math.min(10, gold.size); r++) ideal += 1 / Math.log2(r + 2);
      ndcg.push(dcg / ideal);
    }
    const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
    return {
      r20: mean(r20),
      ndcg10: mean(ndcg),
      kb_p50: pct(bytes, 0.5) / 1024,
      kb_p99: pct(bytes, 0.99) / 1024,
      postings_p50: pct(postings, 0.5),
      ms_p50: pct(ms, 0.5),
      ms_p99: pct(ms, 0.99),
    };
  };

  await runRow(PRODUCTION); // warm file cache and JIT
  const out: Record<string, Awaited<ReturnType<typeof runRow>>> = {};
  for (const [name, change] of Object.entries(ROWS)) {
    out[name] = await runRow({ ...PRODUCTION, ...change });
    const r = out[name];
    console.log(
      `${name.padEnd(42)} R@20 ${r.r20.toFixed(3)}  nDCG@10 ${r.ndcg10.toFixed(3)}  ` +
        `KB p50 ${r.kb_p50.toFixed(0).padStart(5)} p99 ${r.kb_p99.toFixed(0).padStart(5)}  ` +
        `postings ${String(r.postings_p50).padStart(6)}  ms p50 ${r.ms_p50.toFixed(2)} p99 ${r.ms_p99.toFixed(2)}`,
    );
  }
  await writeFile(join(inDir, "eval", "sweep.json"), `${JSON.stringify(out, null, 1)}\n`);
}

await main();
