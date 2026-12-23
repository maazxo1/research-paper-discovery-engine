/**
 * The judging pool (plan step 3.6, doc 08 §2): for each judged query, the union of the top
 * `depth` papers of several systems, the TREC pooling method. Judging the union of
 * different systems' tops lets every system be scored on the same judged pairs.
 *
 *   tsx src/pool.ts prepare --in out/sample
 *     judge/queries.jsonl → judge/queries.parsed.jsonl (adds the production parser's
 *     dense text, which the pipeline embeds into judge/qvec.f4.npy)
 *   tsx src/pool.ts run --in out/sample --site out/sample/site-v3 [--depth 30]
 *     judge/queries.parsed.jsonl + judge/qvec.f4.npy → judge/pool.jsonl
 *
 * Systems: lexical only, dense only, RRF as served (C0) and, when the index carries a
 * learned ranker, RRF reordered by it (E). Each pool row lists the systems that retrieved
 * the paper and its rank in each.
 */
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { HotSet, openIndex } from "@rpde/index-access";
import { plan as makePlan } from "@rpde/query-parser";
import { featureMatrix, predictBatch, wireLists } from "@rpde/ranking";
import { AccumulatorPool, BROWSER_BUDGET, querySignals } from "@rpde/search";
import { dirSource, parseNpyF32 } from "./disk.js";
import { DEFAULT_AS_OF, loadStatic } from "./ltr.js";
import { quickSearch } from "./quick.js";

export interface JudgedQueryIn {
  readonly qid: number;
  readonly cls: string;
  readonly query: string;
}

export interface PoolRow {
  readonly qid: number;
  readonly doc: number;
  /** System name → 1-based rank in that system's top `depth`. */
  readonly ranks: Readonly<Record<string, number>>;
}

/** Union of the systems' tops, in first-seen order (systems in the given order). */
export function poolOf(
  qid: number,
  systems: ReadonlyMap<string, readonly number[]>,
  depth: number,
): PoolRow[] {
  const rows = new Map<number, Record<string, number>>();
  for (const [name, ids] of systems) {
    for (const [k, doc] of ids.slice(0, depth).entries()) {
      const r = rows.get(doc) ?? {};
      r[name] ??= k + 1;
      rows.set(doc, r);
    }
  }
  return [...rows].map(([doc, ranks]) => ({ qid, doc, ranks }));
}

const readJsonl = async <T>(path: string): Promise<T[]> =>
  (await readFile(path, "utf8"))
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l) => JSON.parse(l) as T);

async function prepare(dir: string): Promise<void> {
  const qs = await readJsonl<JudgedQueryIn>(join(dir, "queries.jsonl"));
  const parsed = qs.map((q) => {
    const p = makePlan(q.query);
    return { ...q, class: p.class, dense_text: p.denseText };
  });
  await writeFile(
    join(dir, "queries.parsed.jsonl"),
    `${parsed.map((q) => JSON.stringify(q)).join("\n")}\n`,
  );
  console.log(`parsed ${parsed.length} judged queries`);
}

async function main(): Promise<void> {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: {
      in: { type: "string" },
      site: { type: "string" },
      depth: { type: "string", default: "30" },
      "as-of": { type: "string", default: String(DEFAULT_AS_OF) },
    },
  });
  const usage = "usage: pool.ts prepare --in dir | run --in dir --site dir [--depth 30]";
  if (values.in === undefined) throw new Error(usage);
  const dir = join(resolve(values.in), "judge");
  if (positionals[0] === "prepare") return prepare(dir);
  if (positionals[0] !== "run" || values.site === undefined) throw new Error(usage);
  const depth = Number(values.depth);
  const queries = await readJsonl<JudgedQueryIn>(join(dir, "queries.parsed.jsonl"));
  const vectors = parseNpyF32(new Uint8Array(await readFile(join(dir, "qvec.f4.npy"))));
  if (vectors.rows !== queries.length) throw new Error("one query vector per judged query");

  const source = dirSource(resolve(values.site));
  const handle = await openIndex(source);
  const hot = new HotSet(handle, source);
  await hot.prepare();
  const model = await hot.loadModel();
  const lookup = model === null ? null : await loadStatic(handle, source);
  const pool = new AccumulatorPool();
  const out: PoolRow[] = [];
  for (const [i, q] of queries.entries()) {
    const plan = makePlan(q.query);
    const r = await quickSearch(source, handle, hot, plan, vectors.row(i), pool);
    const systems = new Map<string, readonly number[]>([
      ["lexical", r.lex === null ? [] : [...r.lex.ids]],
      ["dense", r.dense === null ? [] : [...r.dense.ids]],
      ["rrf", r.fusedNoDiv.map((e) => e.id)],
    ]);
    if (model !== null && lookup !== null) {
      const fused = r.fusedNoDiv;
      const x = featureMatrix(
        querySignals(
          plan,
          r.lex?.df ?? new Map(),
          handle.manifest.corpus.n_docs,
          BROWSER_BUDGET.maxTerms,
        ),
        wireLists({ lex: r.lex, dense: r.dense }),
        fused,
        lookup,
        Number(values["as-of"]),
      );
      const s = new Float64Array(fused.length);
      predictBatch(model.forest, x, fused.length, s);
      const order = fused.map((e, k) => ({ id: e.id, s: s[k] as number, k }));
      order.sort((a, b) => b.s - a.s || a.k - b.k);
      systems.set(
        "ltr",
        order.map((e) => e.id),
      );
    }
    out.push(...poolOf(q.qid, systems, depth));
  }
  await writeFile(join(dir, "pool.jsonl"), `${out.map((r) => JSON.stringify(r)).join("\n")}\n`);
  console.log(
    `pool: ${queries.length} queries, ${out.length} pairs (depth ${depth}, ${model === null ? "no learned ranker" : "with the learned ranker"})`,
  );
}

if (process.argv[1]?.endsWith("pool.ts")) {
  main().catch((e: unknown) => {
    console.error(e);
    process.exit(1);
  });
}
