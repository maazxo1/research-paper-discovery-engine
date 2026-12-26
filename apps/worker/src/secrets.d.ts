// Secrets are set with `wrangler secret put` and are not in wrangler.jsonc, so
// `wrangler types` does not know them. The pause switches are normally unset too. Declared on both Env interfaces it generates.
interface RpdeSecrets {
  /** HMAC-SHA256 key for rerank and Deep Search tokens (doc 06 §6). Unset: neither is issued. */
  RERANK_KEY?: string;
  /** "1" stops the daily harvest / the embedding of new papers (doc 09). */
  INGEST_PAUSED?: string;
  EMBED_PAUSED?: string;
  /** "1" includes the daily new papers in searches (ADR-050). Unset: they are only collected. */
  DELTA_SEARCH_ENABLED?: string;
  /** "1" switches Deep Search on (doc 16). Unset: its endpoints answer 404, no link is shown. */
  DEEP_ENABLED?: string;
  /** Bearer token of `GET /v1/admin/status`, 32+ characters. Unset: the endpoint is off. */
  ADMIN_TOKEN?: string;
}

declare global {
  interface Env extends RpdeSecrets {}
  namespace Cloudflare {
    interface Env extends RpdeSecrets {}
  }
}

export {};
