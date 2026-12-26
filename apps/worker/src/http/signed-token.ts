/**
 * Signed tokens: `<purpose>.<base64url(JSON claims)>.<base64url(HMAC-SHA256)>`. The purpose is
 * part of what is signed, so a token issued for one use is never accepted for another even
 * though both are signed with the same secret (doc 06 §6, doc 16 §4).
 */
const enc = new TextEncoder();
const dec = new TextDecoder();

export const MAX_TOKEN_CHARS = 4096;

/** What each token is for; also its version. */
export type TokenPurpose = "v1" | "deep1";

export type OpenResult =
  | { readonly ok: true; readonly payload: unknown }
  | { readonly ok: false; readonly reason: "malformed" | "signature" };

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

export async function seal(
  key: CryptoKey,
  purpose: TokenPurpose,
  payload: unknown,
): Promise<string> {
  const signed = `${purpose}.${b64url(enc.encode(JSON.stringify(payload)))}`;
  const mac = new Uint8Array(await crypto.subtle.sign("HMAC", key, enc.encode(signed)));
  return `${signed}.${b64url(mac)}`;
}

/** Checks the signature (constant time, WebCrypto) before parsing the payload. */
export async function open(
  key: CryptoKey,
  purpose: TokenPurpose,
  token: string,
): Promise<OpenResult> {
  const malformed = { ok: false, reason: "malformed" } as const;
  if (token.length > MAX_TOKEN_CHARS) return malformed;
  const [p, body, mac, ...rest] = token.split(".");
  if (p !== purpose || body === undefined || mac === undefined || rest.length > 0) return malformed;
  const payload = unb64url(body);
  const sig = unb64url(mac);
  if (payload === null || sig === null) return malformed;
  if (!(await crypto.subtle.verify("HMAC", key, sig, enc.encode(`${purpose}.${body}`)))) {
    return { ok: false, reason: "signature" };
  }
  try {
    return { ok: true, payload: JSON.parse(dec.decode(payload)) };
  } catch {
    return malformed;
  }
}
