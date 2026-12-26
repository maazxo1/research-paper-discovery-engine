/**
 * Every Workers AI model the Worker calls, in one place, and what to do when a call fails.
 *
 * Cloudflare retires models: the call then fails with error 5028 while the price list may
 * still show the model (spike 09). There is no automatic replacement for these two. Another
 * embedder's vectors would not be comparable with the index (ADR-030), so searches run on
 * keywords; without the reranker, results keep the ranker's order. The log line below and the
 * daily site check say so, and doc 09 §7 has the runbook.
 *
 * No imports, so Node-side tooling can read it.
 */
export const MODELS = {
  embed: "@cf/qwen/qwen3-embedding-0.6b",
  rerank: "@cf/baai/bge-reranker-base",
} as const;

/** True when Workers AI refused the call because it no longer serves the model. */
export function isRetired(e: unknown): boolean {
  return /\b5028\b/.test(String(e));
}

/** Logs a failed model call; a retired model is an error to act on, not a passing fault. */
export function logModelFailure(model: string, e: unknown, requestId?: string): void {
  const retired = isRetired(e);
  const level = retired ? "error" : "warn";
  console[level](
    JSON.stringify({
      level,
      msg: retired ? "model retired" : "model call failed",
      model,
      ...(requestId === undefined ? {} : { request_id: requestId }),
      error: String(e),
    }),
  );
}
