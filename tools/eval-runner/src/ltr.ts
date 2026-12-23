/**
 * Learning-to-rank training data (plan step 3.7), written with the production code so the
 * trainer sees exactly the features the Worker computes (no train/serve skew):
 *
 *   tsx src/ltr.ts prepare --split train [--in out/sample]
 *       ltr/<split>.queries.jsonl (from `rpde <profile> ltr data`) → the production parser's
 *       plan for each query → ltr/<split>.parsed.jsonl (the pipeline embeds `dense_text`)
 *   tsx src/ltr.ts dump --split train [--in out/sample] [--site out/sample/site-v2]
 *       retrieve(BROWSER_BUDGET) + RRF, then `featureMatrix` over the fused pool →
 *       ltr/<split>.X.f8.npy (rows × N_FEATURES), ltr/<split>.ids.i4.npy (qid, doc) and
 *       ltr/<split>.dump.json (feature names, as-of year, index version, pool recall).
 *
 * Every feature chunk is loaded up front: training rows are the fully warm case. At serving
 * time a cold chunk gives NaN static features, which LightGBM handles as missing values.
 */
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { type AssetSource, HotSet, type IndexHandle, openIndex } from "@rpde/index-access";
import { FEATURE_SHIFT, FeatureChunk, paths } from "@rpde/index-format";
import { plan as makePlan, type Plan } from "@rpde/query-parser";
import { FEATURES, featureMatrix, N_FEATURES, type StaticLookup, wireLists } from "@rpde/ranking";
import { AccumulatorPool, BROWSER_BUDGET, querySignals } from "@rpde/search";
import { dirSource, encodeNpy, parseNpyF32 } from "./disk.js";
import { quickSearch } from "./quick.js";

const REPO = resolve(import.meta.dirname, "../../..");
/** The as-of year of the corpus export (pipeline `config.AS_OF_YEAR`). */
export const DEFAULT_AS_OF = 2026;

/** Every feature chunk of the index, as a lookup (the fully warm case). */
export async function loadStatic(handle: IndexHandle, source: AssetSource): Promise<StaticLookup> {
  const chunks: FeatureChunk[] = [];
  for (let c = 0; c < handle.manifest.features.n_chunks; c++) {
    const bytes = await source.get(paths.feature(handle.v, c));
    if (bytes === null) throw new Error(`missing feature chunk ${c}`);
    chunks.push(new FeatureChunk(bytes));
  }
  const mask = (1 << FEATURE_SHIFT) - 1;
  return (doc) => {
    const src = chunks[doc >>> FEATURE_SHIFT];
    return src === undefined ? null : { src, i: doc & mask };
  };
}

export interface LtrQueryIn {
  /** Dense int32 id (written by `rpde … ltr data`); the source id is `key`. */
  readonly qid: number;
  readonly key?: string;
  readonly split: string;
  readonly query: string;
  /** Graded relevance by base doc id. */
  readonly grades: Readonly<Record<string, number>>;
}

export interface LtrParsed extends LtrQueryIn {
  readonly class: Plan["class"];
  readonly dense_text: string;
}

const readJsonl = async <T>(path: string): Promise<T[]> =>
  (await readFile(path, "utf8"))
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l) => JSON.parse(l) as T);

export function parseLtrQuery(q: LtrQueryIn): LtrParsed {
  // ids.i4.npy stores qids as int32: anything else would silently become 0.
  if (!Number.isInteger(q.qid) || q.qid < 0 || q.qid > 0x7fffffff) {
    throw new Error(`ltr: qid must be a non-negative int32, got ${JSON.stringify(q.qid)}`);
  }
  const p = makePlan(q.query);
  return { ...q, class: p.class, dense_text: p.denseText };
}

async function prepare(dir: string, split: string): Promise<void> {
  const qs = await readJsonl<LtrQueryIn>(join(dir, "ltr", `${split}.queries.jsonl`));
  const out = join(dir, "ltr", `${split}.parsed.jsonl`);
  await writeFile(out, `${qs.map((q) => JSON.stringify(parseLtrQuery(q))).join("\n")}\n`);
  console.log(`parsed ${qs.length} ${split} queries → ${out}`);
}

async function dump(dir: string, site: string, split: string, asOf: number): Promise<void> {
  const ltrDir = join(dir, "ltr");
  const queries = await readJsonl<LtrParsed>(join(ltrDir, `${split}.parsed.jsonl`));
  const vectors = parseNpyF32(new Uint8Array(await readFile(join(ltrDir, `${split}.qvec.f4.npy`))));
  if (vectors.rows !== queries.length) {
    throw new Error(`${split}: ${vectors.rows} query vectors for ${queries.length} queries`);
  }
  const source = dirSource(site);
  const handle = await openIndex(source);
  const hot = new HotSet(handle, source);
  await hot.prepare();
  if (vectors.cols !== handle.manifest.vector.dim) {
    throw new Error(
      `query vectors are ${vectors.cols}-d, the index is ${handle.manifest.vector.dim}-d`,
    );
  }
  // All chunks, so every training row has its static features.
  const lookup = await loadStatic(handle, source);
  const nDocs = handle.manifest.corpus.n_docs;

  const blocks: Float64Array[] = [];
  const ids: number[] = [];
  const pool = new AccumulatorPool();
  let found = 0;
  let rows = 0;
  for (const [i, q] of queries.entries()) {
    const plan = makePlan(q.query);
    const r = await quickSearch(source, handle, hot, plan, vectors.row(i), pool);
    const fused = r.fusedNoDiv;
    // Exactly what the Worker computes from the browser's /rank body.
    const x = featureMatrix(
      querySignals(plan, r.lex?.df ?? new Map(), nDocs, BROWSER_BUDGET.maxTerms),
      wireLists({ lex: r.lex, dense: r.dense }),
      fused,
      lookup,
      asOf,
    );
    blocks.push(x);
    for (const e of fused) ids.push(q.qid, e.id);
    rows += fused.length;
    if (fused.some((e) => q.grades[String(e.id)] === 3)) found++;
  }
  const X = new Float64Array(rows * N_FEATURES);
  let off = 0;
  for (const b of blocks) {
    X.set(b, off);
    off += b.length;
  }
  await writeFile(join(ltrDir, `${split}.X.f8.npy`), encodeNpy(X, rows, N_FEATURES));
  await writeFile(join(ltrDir, `${split}.ids.i4.npy`), encodeNpy(Int32Array.from(ids), rows, 2));
  const meta = {
    split,
    features: [...FEATURES],
    as_of_year: asOf,
    index_version: handle.v,
    n_docs: nDocs,
    queries: queries.length,
    rows,
    /** Queries whose cited paper is in the fused pool: the ceiling for any reranker. */
    pool_recall: queries.length === 0 ? 0 : found / queries.length,
  };
  await writeFile(join(ltrDir, `${split}.dump.json`), `${JSON.stringify(meta, null, 1)}\n`);
  console.log(
    `${split}: ${queries.length} queries, ${rows} rows, cited paper in pool for ${(100 * meta.pool_recall).toFixed(1)}%`,
  );
}

async function main(): Promise<void> {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: {
      in: { type: "string", default: join(REPO, "out/sample") },
      site: { type: "string" },
      split: { type: "string" },
      "as-of": { type: "string", default: String(DEFAULT_AS_OF) },
    },
  });
  const dir = resolve(values.in);
  const split = values.split;
  if (split === undefined) throw new Error("--split is required");
  const cmd = positionals[0];
  if (cmd === "prepare") await prepare(dir, split);
  else if (cmd === "dump") {
    await dump(dir, resolve(values.site ?? join(dir, "site")), split, Number(values["as-of"]));
  } else throw new Error("usage: ltr.ts prepare|dump --split s [--in dir] [--site dir]");
}

if (process.argv[1]?.endsWith("ltr.ts")) {
  main().catch((e: unknown) => {
    console.error(e);
    process.exit(1);
  });
}
