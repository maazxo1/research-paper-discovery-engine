/**
 * The lists the adaptive rerank works on (plan step 3.8, rows G, G1, H): for each query, the
 * first page in the served learned-ranker order with the ranker scores as the Worker signs
 * them into the rerank token, and what the retired skip rule v1 (row H, ADR-039) would decide. The pipeline
 * (`rpde … rerank`) adds the cross-encoder scores and measures the blend.
 *
 *   tsx src/rerank.ts --in out/sample --site out/sample/site-v4 --set judged-dev
 *     judged-dev | judged-test: ltr/<set>.parsed.jsonl + ltr/<set>.qvec.f4.npy
 *     litsearch: eval/queries.jsonl + eval/query-vectors.f32.npy
 *   → rerank/<set>.lists.jsonl
 */
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { HotSet, openIndex } from "@rpde/index-access";
import { plan as makePlan } from "@rpde/query-parser";
import { wireScore } from "@rpde/ranking";
import { AccumulatorPool, RERANK_TOP } from "@rpde/search";
import { dirSource, parseNpyF32 } from "./disk.js";
import { loadStatic } from "./ltr.js";
import { ltrRanking, servedPrior } from "./ltr-order.js";
import { overlapAt10, type QppDecision, qppDecide, scoreGap } from "./qpp-v1.js";
import { quickSearch } from "./quick.js";

/** Results per page: the Worker reranks the first page, at most RERANK_TOP papers. */
export const PAGE_SIZE = 20;
/** Papers kept per query, for recall metrics below the reranked page. */
const DEPTH = 100;

export interface RerankList {
  readonly qid: number;
  readonly query: string;
  readonly class: string;
  /** Served order, best first. */
  readonly docs: readonly number[];
  /** Ranker scores of the first page (the items that would be reranked). */
  readonly ltr: readonly number[];
  readonly overlap10: number | null;
  readonly gap: number | null;
  /** Skip rule v1's decision while the day's rerank budget is untouched. */
  readonly qpp: QppDecision;
}

const orNull = (x: number): number | null => (Number.isNaN(x) ? null : x);

/** As the Worker's rank step (apps/worker/src/search/shape.ts), without pins or filters. */
export function rerankList(
  q: { readonly qid: number; readonly query: string; readonly class: string },
  order: readonly { readonly id: number; readonly ltr: number }[],
  lex: ArrayLike<number> | null,
  dense: ArrayLike<number> | null,
): RerankList {
  const page = order.slice(0, Math.min(RERANK_TOP, PAGE_SIZE));
  const ltr = page.map((e) => wireScore(e.ltr));
  const overlap10 = overlapAt10(lex, dense);
  const gap = scoreGap(ltr);
  return {
    qid: q.qid,
    query: q.query,
    class: q.class,
    docs: order.slice(0, DEPTH).map((e) => e.id),
    ltr,
    overlap10: orNull(overlap10),
    gap: orNull(gap),
    qpp: qppDecide({
      queryClass: q.class,
      overlap10,
      gap,
      budgetLeft: 1,
      candidates: page.length,
    }),
  };
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: { in: { type: "string" }, site: { type: "string" }, set: { type: "string" } },
  });
  const { in: inDir, site, set } = values;
  if (inDir === undefined || site === undefined || set === undefined) {
    throw new Error("usage: rerank.ts --in dir --site dir --set judged-dev|judged-test|litsearch");
  }
  const dir = resolve(inDir);
  const [queriesPath, vectorsPath] =
    set === "litsearch"
      ? [join(dir, "eval/queries.jsonl"), join(dir, "eval/query-vectors.f32.npy")]
      : [join(dir, `ltr/${set}.parsed.jsonl`), join(dir, `ltr/${set}.qvec.f4.npy`)];
  const queries = (await readFile(queriesPath, "utf8"))
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l) => JSON.parse(l) as { qid: number; query: string });
  const vectors = parseNpyF32(new Uint8Array(await readFile(vectorsPath)));
  if (vectors.rows !== queries.length) {
    throw new Error(`${set}: ${vectors.rows} query vectors for ${queries.length} queries`);
  }

  const source = dirSource(resolve(site));
  const handle = await openIndex(source);
  const hot = new HotSet(handle, source);
  await hot.prepare();
  const model = await hot.loadModel();
  const prior = await servedPrior(hot);
  if (model === null) throw new Error("the index carries no learned ranker: nothing to rerank");
  const lookup = await loadStatic(handle, source);
  const pool = new AccumulatorPool();
  const lines: string[] = [];
  for (const [i, q] of queries.entries()) {
    const plan = makePlan(q.query);
    const r = await quickSearch(source, handle, hot, plan, vectors.row(i), pool);
    const { pool: order, scores } = ltrRanking(
      model,
      plan,
      r,
      handle.manifest.corpus.n_docs,
      lookup,
      prior,
    );
    const ranked = order.flatMap((e) => {
      const ltr = scores.get(e.id);
      return ltr === undefined ? [] : [{ id: e.id, ltr }];
    });
    lines.push(
      JSON.stringify(
        rerankList(
          { qid: q.qid, query: q.query, class: plan.class },
          ranked,
          r.lex?.ids ?? null,
          r.dense?.ids ?? null,
        ),
      ),
    );
  }
  await mkdir(join(dir, "rerank"), { recursive: true });
  const out = join(dir, "rerank", `${set}.lists.jsonl`);
  await writeFile(out, `${lines.join("\n")}\n`);
  console.log(`${set}: ${lines.length} lists → ${out}`);
}

if (process.argv[1]?.endsWith("rerank.ts")) {
  main().catch((e: unknown) => {
    console.error(e);
    process.exit(1);
  });
}
