/**
 * Query performance prediction for the adaptive cascade (doc 06 §7, rule v1): rerank only
 * when it is likely to help and the rerank budget allows it. The signals are cheap and
 * already computed by the time the rank step runs.
 */

/** How many top results the cross-encoder reranks (doc 06 §6). */
export const RERANK_TOP = 25;
/** Lexical and dense agree on at least this share of their top 10: an "easy" query. */
export const EASY_OVERLAP = 0.6;
/** LTR gap between rank 1 and rank 10, in standard deviations of the top-25 scores. */
export const EASY_GAP = 2.0;
/** Natural-language questions are always reranked while the bucket is above this share. */
export const NL_ALWAYS_ABOVE = 0.3;

export interface QppSignals {
  readonly queryClass: string;
  /** |lex top 10 ∩ dense top 10| / 10; NaN when either engine did not run. */
  readonly overlap10: number;
  /** (s₁ − s₁₀) / sd(top-25 LTR scores); NaN with fewer than 10 scored results. */
  readonly gap: number;
  /** Remaining share of today's rerank bucket, 0..1. */
  readonly budgetLeft: number;
  /** Results that would be reranked. */
  readonly candidates: number;
}

export type QppDecision = "rerank" | "skip-easy" | "skip-budget" | "skip-few";

export function overlapAt10(
  lex: ArrayLike<number> | null,
  dense: ArrayLike<number> | null,
): number {
  if (lex === null || dense === null) return Number.NaN;
  const top = new Set(Array.from(lex).slice(0, 10));
  let n = 0;
  for (const id of Array.from(dense).slice(0, 10)) if (top.has(id)) n++;
  return n / 10;
}

/** The score gap between ranks 1 and 10 of `scores` (best first), scaled by their spread. */
export function scoreGap(scores: ArrayLike<number>): number {
  const top = Array.from(scores).slice(0, RERANK_TOP);
  if (top.length < 10) return Number.NaN;
  const mean = top.reduce((a, b) => a + b, 0) / top.length;
  const sd = Math.sqrt(top.reduce((a, b) => a + (b - mean) ** 2, 0) / top.length);
  return sd === 0 ? 0 : ((top[0] as number) - (top[9] as number)) / sd;
}

/** Rule v1 (doc 06 §7). Pure, so the decision can be logged and evaluated offline. */
export function qppDecide(s: QppSignals): QppDecision {
  if (s.candidates < 2) return "skip-few";
  if (!(s.budgetLeft > 0)) return "skip-budget";
  if (s.queryClass === "natural" && s.budgetLeft > NL_ALWAYS_ABOVE) return "rerank";
  if (s.overlap10 >= EASY_OVERLAP && s.gap >= EASY_GAP) return "skip-easy";
  return "rerank";
}
