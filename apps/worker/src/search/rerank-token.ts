/**
 * Rerank tokens (doc 06 §6, doc 07; plan step 3.8). `POST /v1/search/rank` issues one when
 * query performance prediction says a cross-encoder pass will help. It binds the query, the
 * doc ids to rerank (in LTR order), their LTR scores (for the blend), the index version, a
 * nonce and a 2-minute expiry, signed with HMAC-SHA256 under a Worker secret. The browser
 * sends the titles and snippets it already has; the token stops it from reranking any list
 * but the one the Worker ranked, from forging LTR scores, and (with the nonce, claimed once
 * in BudgetDO) from reranking twice.
 *
 * Format: `v1.<base64url(JSON payload)>.<base64url(HMAC)>`.
 */

import { hmacKey, open, seal } from "../http/signed-token.js";

export { hmacKey, MAX_TOKEN_CHARS, newNonce } from "../http/signed-token.js";

export const TOKEN_TTL_S = 120;

export interface RerankClaims {
  /** The query string as the Worker parsed it (`q`). */
  readonly q: string;
  /** Doc ids to rerank, LTR order. */
  readonly ids: readonly number[];
  /** Their LTR scores (6 significant digits). */
  readonly s: readonly number[];
  /** Index version the ids belong to. */
  readonly v: number;
  /** Expiry, Unix seconds. */
  readonly exp: number;
  /** Random nonce: a token reranks once. */
  readonly n: string;
}

export type VerifyResult =
  | { readonly ok: true; readonly claims: RerankClaims }
  | { readonly ok: false; readonly reason: "malformed" | "signature" | "expired" };

export function signToken(key: CryptoKey, claims: RerankClaims): Promise<string> {
  return seal(key, "v1", claims);
}

const isInts = (x: unknown): x is number[] =>
  Array.isArray(x) && x.every((v) => Number.isInteger(v) && v >= 0);
const isNums = (x: unknown): x is number[] =>
  Array.isArray(x) && x.every((v) => typeof v === "number" && Number.isFinite(v));

export async function verifyToken(
  key: CryptoKey,
  token: string,
  nowS: number = Math.floor(Date.now() / 1000),
): Promise<VerifyResult> {
  const r = await open(key, "v1", token);
  if (!r.ok) return r;
  const c = (r.payload ?? {}) as Partial<RerankClaims>;
  if (
    typeof c.q !== "string" ||
    !isInts(c.ids) ||
    !isNums(c.s) ||
    c.ids.length !== c.s.length ||
    !Number.isInteger(c.v) ||
    !Number.isInteger(c.exp) ||
    typeof c.n !== "string"
  ) {
    return { ok: false, reason: "malformed" };
  }
  if ((c.exp as number) < nowS) return { ok: false, reason: "expired" };
  return { ok: true, claims: c as RerankClaims };
}

/** What the rank step needs to issue tokens: null when `RERANK_KEY` is not set. */
export function rerankConfig(
  env: Env,
  shareLeft: (env: Env) => Promise<number>,
): () => Promise<{ key: CryptoKey; share: number } | null> {
  return async () => {
    const secret = env.RERANK_KEY;
    if (secret === undefined || secret === "") return null;
    const [key, share] = await Promise.all([hmacKey(secret), shareLeft(env)]);
    return { key, share };
  };
}
