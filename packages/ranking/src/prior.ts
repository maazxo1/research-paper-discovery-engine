/**
 * The citation boost (doc 06 §5.1, ADR-047): among papers that match about equally well,
 * the one the field cites comes first.
 *
 *   final = z(ranker score) + beta · level / 15
 *
 * The ranker's scores are standardised over the candidates, so `beta` means the same for every
 * query: the most a citation level can add, in standard deviations of relevance. The level is
 * a log-scaled citation signal in 16 steps, so the boost saturates and is bounded, and it can
 * only raise a paper. It is applied after the ranker because the ranker's labels grade topic
 * match and cannot teach it which paper people look for.
 */
import { zScores } from "./blend.js";

/** Not in any deployed index yet: the value waits for the gate of ADR-047. */
export const CITATION_PRIOR = { signal: "cites_log", beta: 1 } as const;

/** Levels are 4 bits: 0 (uncited) to 15. */
export const PRIOR_LEVELS = 16;

/** A 0..255 feature as a level, rounded to nearest. */
export const priorLevel = (feature: number): number =>
  Math.round((feature * (PRIOR_LEVELS - 1)) / 255);

/** Boosted scores, one per candidate. `beta` 0 keeps the ranker's order. */
export function boostScores(
  scores: ArrayLike<number>,
  levels: ArrayLike<number>,
  beta: number,
): Float64Array {
  if (scores.length !== levels.length) throw new Error("prior: one level per score");
  if (!(beta >= 0)) throw new RangeError("prior: beta must not be negative");
  const out = zScores(scores);
  for (let i = 0; i < out.length; i++) {
    out[i] = (out[i] as number) + (beta * (levels[i] as number)) / (PRIOR_LEVELS - 1);
  }
  return out;
}
