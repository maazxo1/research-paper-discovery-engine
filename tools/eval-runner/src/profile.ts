/**
 * CPU profile of the served search path (apps/worker/src/search/route.ts) over the built
 * index, with every file preloaded into memory so the numbers are compute only: no disk,
 * no network. Stages are timed one at a time, so the sum is the request's synchronous CPU
 * minus what workerd adds (receiving asset bytes, the HTTP layer, isolate start-up).
 *
 *   tsx src/profile.ts [--in out/sample] [--site out/sample/site] [--n 400] [--cold]
 *
 * --cold models a fresh isolate on every query: hot set and accumulator are rebuilt.
 * Run with `node --cpu-prof --import tsx src/profile.ts` for a flame graph.
 */
import { readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import {
  type AssetSource,
  BudgetedSource,
  HotSet,
  openIndex,
  SEARCH_READ_LIMITS,
} from "@rpde/index-access";
import type { LexTerm } from "@rpde/query-parser";
import type { RankedList } from "@rpde/ranking";
import { Accumulator, facets, fuse, packPaths, searchDense, searchLexical } from "@rpde/search";
import { dirSource, parseNpyF32 } from "./disk.js";
import type { PreparedQuery } from "./main.js";
import { WAVE_A_READS } from "./quick.js";

/** Reads each file from disk once, then serves it from memory (a copy, like a fetch). */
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

const STAGES = ["hot1", "lex", "dense", "features", "fuse", "facets", "json", "total"] as const;
type Stage = (typeof STAGES)[number];

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      in: { type: "string", default: "out/sample" },
      site: { type: "string" },
      n: { type: "string", default: "400" },
      cold: { type: "boolean", default: false },
      "reuse-acc": { type: "boolean", default: false },
    },
  });
  const repo = resolve(import.meta.dirname, "../../..");
  const inDir = resolve(repo, values.in);
  const site = resolve(values.site ?? join(inDir, "site"));
  const queries = (await readFile(join(inDir, "eval", "queries.jsonl"), "utf8"))
    .trim()
    .split("\n")
    .map((l) => JSON.parse(l) as PreparedQuery);
  const vectors = parseNpyF32(
    new Uint8Array(await readFile(join(inDir, "eval", "query-vectors.f32.npy"))),
  );
  const base = memoized(dirSource(site));
  const handle = await openIndex(base);
  const n = Math.min(Number(values.n), queries.length);

  // Warm the file cache and the JIT so neither is counted.
  {
    const hot = new HotSet(handle, base);
    for (let i = 0; i < n; i++) await run(i, hot, new Accumulator(18), null);
  }

  const samples: Record<Stage, number[]> = Object.fromEntries(STAGES.map((s) => [s, []])) as never;
  const bytes: number[] = [];
  let hot = new HotSet(handle, base);
  const acc = new Accumulator(18);
  for (let i = 0; i < n; i++) {
    if (values.cold) hot = new HotSet(handle, base);
    const t = await run(i, hot, values["reuse-acc"] ? acc : null, bytes);
    for (const s of STAGES) samples[s].push(t[s]);
  }

  const pct = (xs: number[], q: number): number => {
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.floor(q * (s.length - 1))] as number;
  };
  console.log(`${n} queries, ${values.cold ? "cold" : "warm"} isolate, ms (compute only)`);
  console.log("stage      p50     p90     p99     max");
  for (const s of STAGES) {
    const xs = samples[s];
    console.log(
      `${s.padEnd(8)} ${[0.5, 0.9, 0.99, 1].map((q) => pct(xs, q).toFixed(2).padStart(7)).join(" ")}`,
    );
  }
  console.log(`bytes read p50 ${(pct(bytes, 0.5) / 1024).toFixed(0)} KB`);

  async function run(
    i: number,
    hotSet: HotSet,
    accumulator: Accumulator | null,
    bytesOut: number[] | null,
  ): Promise<Record<Stage, number>> {
    const q = queries[i] as PreparedQuery;
    const vec = vectors.row(i);
    const t: Record<Stage, number> = Object.fromEntries(STAGES.map((s) => [s, 0])) as never;
    const t0 = performance.now();
    const source = new BudgetedSource(base, SEARCH_READ_LIMITS);
    let at = performance.now();
    const lap = (s: Stage): void => {
      const now = performance.now();
      t[s] += now - at;
      at = now;
    };
    await hotSet.prepare();
    lap("hot1");
    const terms: readonly LexTerm[] = q.lex_terms;
    const packCount = packPaths(
      handle,
      terms.map((x) => x.term),
    ).length;
    const lex =
      terms.length === 0
        ? null
        : await searchLexical(source, handle, terms, {
            ...(accumulator === null ? {} : { accumulator }),
          });
    lap("lex");
    const dense = await searchDense(source, handle, hotSet.centroids, vec, {
      maxReads: Math.max(0, WAVE_A_READS - packCount),
    });
    lap("dense");
    await hotSet.prepare(new Set([...(lex?.ids ?? []), ...dense.ids]));
    lap("features");
    const lists: RankedList[] = [];
    if (lex !== null) lists.push({ name: "lex", ids: [...lex.ids], weight: q.weights.lexical });
    lists.push({ name: "dense", ids: [...dense.ids], weight: q.weights.dense });
    const pool = fuse(lists, []);
    lap("fuse");
    const f = facets(pool, hotSet);
    lap("facets");
    const body = JSON.stringify({
      results: pool.slice(0, 20).map((e) => ({ doc: e.id, is_new: false, card: null })),
      pool: pool.length,
      facets: f,
    });
    if (body.length === 0) throw new Error("empty body");
    lap("json");
    t.total = performance.now() - t0;
    bytesOut?.push(source.bytes);
    return t;
  }
}

await main();
