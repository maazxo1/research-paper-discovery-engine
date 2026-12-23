/**
 * Learning-to-rank in the served path (doc 06 §5, plan step 3.7): the query signals the
 * feature extractor needs, and the reorder of the fused pool by model score. Shared by the
 * Worker and the training dump, so both compute the same thing.
 */
import type { Plan } from "@rpde/query-parser";
import { idfMax, type QuerySignals } from "@rpde/ranking";
import type { PoolEntry } from "./fuse.js";

/** Query features over the terms actually searched: the plan's first `maxTerms`. */
export function querySignals(
  plan: Plan,
  df: ReadonlyMap<string, number>,
  nDocs: number,
  maxTerms: number,
): QuerySignals {
  const terms = plan.lexTerms.slice(0, maxTerms);
  return {
    nTerms: terms.length,
    idfMax: idfMax(
      nDocs,
      terms.map((t) => df.get(t.term) ?? 0),
    ),
    queryClass: plan.class,
  };
}

/**
 * Reorders `pool` by `score` (one value per entry of `ranked`, the entries the model scores).
 * Pinned entries stay at the head and every entry the model does not score (delta papers,
 * which the model was not trained on) keeps its fused position; the scored entries fill the
 * remaining slots best first, ties in fused order. Returns a new array.
 */
export function ltrReorder(
  pool: readonly PoolEntry[],
  isScored: (e: PoolEntry) => boolean,
  score: (ranked: readonly PoolEntry[]) => Float64Array,
): {
  readonly pool: PoolEntry[];
  readonly ranked: readonly PoolEntry[];
  readonly scores: Float64Array;
} {
  const slots: number[] = [];
  const ranked: PoolEntry[] = [];
  for (const [i, e] of pool.entries()) {
    if (!e.pinned && isScored(e)) {
      slots.push(i);
      ranked.push(e);
    }
  }
  const scores = score(ranked);
  if (scores.length !== ranked.length) throw new Error("ltrReorder: one score per entry");
  const order = ranked.map((_, k) => k);
  order.sort((a, b) => (scores[b] as number) - (scores[a] as number) || a - b);
  const out = [...pool];
  for (const [j, slot] of slots.entries()) out[slot] = ranked[order[j] as number] as PoolEntry;
  return { pool: out, ranked, scores };
}
