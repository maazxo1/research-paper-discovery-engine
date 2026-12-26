// Secrets are set with `wrangler secret put` and are not in wrangler.jsonc, so
// `wrangler types` does not know them. The pause switches are normally unset too. Declared on both Env interfaces it generates.
interface RpdeSecrets {
  /** HMAC-SHA256 key for rerank tokens (doc 06 §6). Unset: no token is issued. */
  RERANK_KEY?: string;
  /** "1" stops the daily harvest / the embedding of new papers (doc 09). */
  INGEST_PAUSED?: string;
  EMBED_PAUSED?: string;
}

declare global {
  interface Env extends RpdeSecrets {}
  namespace Cloudflare {
    interface Env extends RpdeSecrets {}
  }
}

export {};
