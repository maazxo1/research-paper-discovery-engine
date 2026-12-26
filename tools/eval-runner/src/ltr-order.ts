/**
 * The served learned-ranker order of one quick search (row E, the judging pool): the Worker's
 * own rank step (`rankPool`), with the engines' wire-rounded scores. Index papers only; there
 * are no pins or delta papers offline.
 */
import type { HotSet } from "@rpde/index-access";
import type { LtrModel } from "@rpde/index-format";
import type { Plan } from "@rpde/query-parser";
import { priorLevel, type StaticLookup, wireLists } from "@rpde/ranking";
import {
  BROWSER_BUDGET,
  type CitationPrior,
  type PoolEntry,
  querySignals,
  type RankedPool,
  rankPool,
} from "@rpde/search";
import type { QuickRun } from "./quick.js";

/** The boost the index ships, as the Worker applies it; null when it has none. */
export async function servedPrior(hot: HotSet): Promise<CitationPrior | null> {
  const boost = hot.index.manifest.prior;
  if (boost === undefined) return null;
  const features = await hot.loadFeatures();
  return { beta: boost.beta, level: (doc) => priorLevel(features.citesLog(doc)) };
}

export function ltrRun(
  model: LtrModel,
  plan: Plan,
  r: QuickRun,
  nDocs: number,
  lookup: StaticLookup,
  prior: CitationPrior | null,
): RankedPool {
  const q = querySignals(plan, r.lex?.df ?? new Map(), nDocs, BROWSER_BUDGET.maxTerms);
  return rankPool(r.fusedNoDiv, model, q, wireLists({ lex: r.lex, dense: r.dense }), lookup, prior);
}

/** The served order and the final score of every ranked paper. */
export function ltrRanking(...args: Parameters<typeof ltrRun>): {
  readonly pool: PoolEntry[];
  readonly scores: ReadonlyMap<number, number>;
} {
  const { pool, ranked, scores } = ltrRun(...args);
  return { pool, scores: new Map(ranked.map((e, k) => [e.id, scores[k] as number])) };
}

export const ltrOrder = (...args: Parameters<typeof ltrRun>): PoolEntry[] => ltrRun(...args).pool;
