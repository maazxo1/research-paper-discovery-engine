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

export const TOKEN_TTL_S = 120;
export const MAX_TOKEN_CHARS = 4096;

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

const enc = new TextEncoder();
const dec = new TextDecoder();

function b64url(bytes: Uint8Array): string {
  let s = "";
  for (const b of bytes) s += String.fromCharCode(b);
  return btoa(s).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
}

function unb64url(s: string): Uint8Array | null {
  if (!/^[\w-]*$/.test(s)) return null;
  try {
    const bin = atob(s.replaceAll("-", "+").replaceAll("_", "/"));
    return Uint8Array.from(bin, (c) => c.charCodeAt(0));
  } catch {
    return null;
  }
}

const keys = new Map<string, Promise<CryptoKey>>();

/** The HMAC key, imported once per isolate per secret value. */
export function hmacKey(secret: string): Promise<CryptoKey> {
  let k = keys.get(secret);
  if (k === undefined) {
    k = crypto.subtle.importKey(
      "raw",
      enc.encode(secret),
      { name: "HMAC", hash: "SHA-256" },
      false,
      ["sign", "verify"],
    );
    keys.set(secret, k);
  }
  return k;
}

export function newNonce(): string {
  return b64url(crypto.getRandomValues(new Uint8Array(12)));
}

export async function signToken(key: CryptoKey, claims: RerankClaims): Promise<string> {
  const body = b64url(enc.encode(JSON.stringify(claims)));
  const mac = new Uint8Array(await crypto.subtle.sign("HMAC", key, enc.encode(`v1.${body}`)));
  return `v1.${body}.${b64url(mac)}`;
}

const isInts = (x: unknown): x is number[] =>
  Array.isArray(x) && x.every((v) => Number.isInteger(v) && v >= 0);
const isNums = (x: unknown): x is number[] =>
  Array.isArray(x) && x.every((v) => typeof v === "number" && Number.isFinite(v));

/** Checks the signature (constant time, WebCrypto) before looking at the claims. */
export async function verifyToken(
  key: CryptoKey,
  token: string,
  nowS: number = Math.floor(Date.now() / 1000),
): Promise<VerifyResult> {
  if (token.length > MAX_TOKEN_CHARS) return { ok: false, reason: "malformed" };
  const parts = token.split(".");
  if (parts.length !== 3 || parts[0] !== "v1") return { ok: false, reason: "malformed" };
  const body = unb64url(parts[1] as string);
  const mac = unb64url(parts[2] as string);
  if (body === null || mac === null) return { ok: false, reason: "malformed" };
  const valid = await crypto.subtle.verify("HMAC", key, mac, enc.encode(`v1.${parts[1]}`));
  if (!valid) return { ok: false, reason: "signature" };
  let c: Partial<RerankClaims>;
  try {
    c = JSON.parse(dec.decode(body)) as Partial<RerankClaims>;
  } catch {
    return { ok: false, reason: "malformed" };
  }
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
