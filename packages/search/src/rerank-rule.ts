/**
 * When the rank step offers a rerank (doc 06 §7, ADR-039): every first page, while the day's
 * rerank budget lasts. No cheap signal (engine overlap, score gap, query class or length)
 * predicted which queries gain, so none is used to skip one.
 */

/** Most top results the cross-encoder reranks (doc 06 §6). */
export const RERANK_TOP = 25;

export type RerankDecision = "rerank" | "skip-budget" | "skip-few";

/** `candidates`: results that would be reranked. `budgetLeft`: share of today's bucket, 0..1. */
export function rerankDecide(candidates: number, budgetLeft: number): RerankDecision {
  if (candidates < 2) return "skip-few";
  return budgetLeft > 0 ? "rerank" : "skip-budget"; // NaN: no budget known, so none spent
}
