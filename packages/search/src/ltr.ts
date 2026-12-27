/**
 * Learning-to-rank in the served path (doc 06 §5, plan step 3.7): the query signals the
 * feature extractor needs, and the reorder of the fused pool by model score. Shared by the
 * Worker and the training dump, so both compute the same thing.
 */
import type { LtrModel } from "@rpde/index-format";
import type { Plan } from "@rpde/query-parser";
import {
  boostScores,
  featureMatrix,
  idfMax,
  N_FEATURES,
  predictBatch,
  type QuerySignals,
  type RetrievedLists,
  type StaticLookup,
} from "@rpde/ranking";
import { DELTA_ID_BASE, type PoolEntry } from "./fuse.js";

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

/** The citation boost (ADR-047): its strength, and a paper's level (0..15). */
export interface CitationPrior {
  readonly beta: number;
  readonly level: (doc: number) => number;
}

export interface RankedPool {
  readonly pool: PoolEntry[];
  /** The index papers that were scored, in fused order. */
  readonly ranked: readonly PoolEntry[];
  /** Their final scores: the model's, or with a prior the boosted ones. */
  readonly scores: Float64Array;
  /** Their model scores. */
  readonly model: Float64Array;
  /** The features the model saw for a paper; null if it was not scored. */
  readonly features: (id: number) => Float64Array | null;
}

/**
 * The served rank step: model scores over the fused pool's index papers, then the citation
 * boost. The Worker and the evaluation call this one function, so the served order is the
 * evaluated one. The boost applies to every candidate or, with `prior` null, to none: it is
 * never computed from partly loaded data.
 */
export function rankPool(
  pool: readonly PoolEntry[],
  model: LtrModel,
  q: QuerySignals,
  signals: RetrievedLists,
  lookup: StaticLookup,
  prior: CitationPrior | null,
): RankedPool {
  let raw = new Float64Array(0);
  let rows: Float64Array = new Float64Array(0);
  const rowOf = new Map<number, number>();
  const r = ltrReorder(
    pool,
    (e) => e.id < DELTA_ID_BASE,
    (ranked) => {
      rows = featureMatrix(q, signals, ranked, lookup, model.meta.asOfYear);
      ranked.forEach((e, k) => {
        rowOf.set(e.id, k);
      });
      raw = new Float64Array(ranked.length);
      predictBatch(model.forest, rows, ranked.length, raw);
      if (prior === null) return raw;
      return boostScores(
        raw,
        ranked.map((e) => prior.level(e.id)),
        prior.beta,
      );
    },
  );
  return {
    ...r,
    model: raw,
    features: (id) => {
      const k = rowOf.get(id);
      return k === undefined ? null : rows.subarray(k * N_FEATURES, (k + 1) * N_FEATURES);
    },
  };
}
