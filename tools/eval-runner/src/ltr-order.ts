/**
 * The served learned-ranker order of one quick search (row E, the judging pool): exactly
 * the Worker's rank step (apps/worker/src/search/shape.ts): `ltrReorder` over the fused
 * pool, features from `featureMatrix` with the engines' wire-rounded scores, the model's own
 * as-of year. Index papers only; there are no pins or delta papers offline.
 */
import type { LtrModel } from "@rpde/index-format";
import type { Plan } from "@rpde/query-parser";
import { featureMatrix, predictBatch, type StaticLookup, wireLists } from "@rpde/ranking";
import {
  BROWSER_BUDGET,
  DELTA_ID_BASE,
  ltrReorder,
  type PoolEntry,
  querySignals,
} from "@rpde/search";
import type { QuickRun } from "./quick.js";

/** The served order and the model score of every ranked paper. */
export function ltrRanking(
  model: LtrModel,
  plan: Plan,
  r: QuickRun,
  nDocs: number,
  lookup: StaticLookup,
): { readonly pool: PoolEntry[]; readonly scores: ReadonlyMap<number, number> } {
  const q = querySignals(plan, r.lex?.df ?? new Map(), nDocs, BROWSER_BUDGET.maxTerms);
  const signals = wireLists({ lex: r.lex, dense: r.dense });
  const { pool, ranked, scores } = ltrReorder(
    r.fusedNoDiv,
    (e) => e.id < DELTA_ID_BASE,
    (ranked) => {
      const x = featureMatrix(q, signals, ranked, lookup, model.meta.asOfYear);
      const out = new Float64Array(ranked.length);
      predictBatch(model.forest, x, ranked.length, out);
      return out;
    },
  );
  return { pool, scores: new Map(ranked.map((e, k) => [e.id, scores[k] as number])) };
}

export const ltrOrder = (...args: Parameters<typeof ltrRanking>): PoolEntry[] =>
  ltrRanking(...args).pool;
