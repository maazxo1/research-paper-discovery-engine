/**
 * Query vectors on the wire (`GET /v1/search/embed`, ADR-031): float16, little-endian,
 * base64 (RFC 4648, with padding). 2 KiB for 1024 dimensions, and the same precision as the
 * D1 embedding cache (ADR-028), so a cached and a fresh vector rank identically.
 * Base64 is implemented here so the package needs no runtime globals (Worker, browser, Node).
 */
import { f16ToF32, f32ToF16 } from "./f16.js";

const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const LOOKUP = new Int16Array(128).fill(-1);
for (let i = 0; i < ALPHABET.length; i++) LOOKUP[ALPHABET.charCodeAt(i)] = i;

export function encodeBase64(bytes: Uint8Array): string {
  let out = "";
  let i = 0;
  for (; i + 2 < bytes.length; i += 3) {
    const n =
      ((bytes[i] as number) << 16) | ((bytes[i + 1] as number) << 8) | (bytes[i + 2] as number);
    out += `${ALPHABET[n >> 18]}${ALPHABET[(n >> 12) & 63]}${ALPHABET[(n >> 6) & 63]}${ALPHABET[n & 63]}`;
  }
  const rest = bytes.length - i;
  if (rest === 1) {
    const n = (bytes[i] as number) << 16;
    out += `${ALPHABET[n >> 18]}${ALPHABET[(n >> 12) & 63]}==`;
  } else if (rest === 2) {
    const n = ((bytes[i] as number) << 16) | ((bytes[i + 1] as number) << 8);
    out += `${ALPHABET[n >> 18]}${ALPHABET[(n >> 12) & 63]}${ALPHABET[(n >> 6) & 63]}=`;
  }
  return out;
}

/** Strict decoder: throws RangeError on any character outside the alphabet or bad padding. */
export function decodeBase64(s: string): Uint8Array {
  if (s.length % 4 !== 0) throw new RangeError("base64: length is not a multiple of 4");
  const pad = s.endsWith("==") ? 2 : s.endsWith("=") ? 1 : 0;
  const out = new Uint8Array((s.length / 4) * 3 - pad);
  let o = 0;
  for (let i = 0; i < s.length; i += 4) {
    let n = 0;
    for (let j = 0; j < 4; j++) {
      const c = s.charCodeAt(i + j);
      const isPad = c === 61 && i + 4 === s.length && j >= 4 - pad;
      const v = isPad ? 0 : c < 128 ? (LOOKUP[c] as number) : -1;
      if (v < 0) throw new RangeError("base64: invalid character");
      n = (n << 6) | v;
    }
    if (o < out.length) out[o++] = n >> 16;
    if (o < out.length) out[o++] = (n >> 8) & 255;
    if (o < out.length) out[o++] = n & 255;
  }
  return out;
}

export function encodeVectorB64(v: ArrayLike<number>): string {
  const bytes = new Uint8Array(v.length * 2);
  for (let i = 0; i < v.length; i++) {
    const h = f32ToF16(v[i] as number);
    bytes[2 * i] = h & 255;
    bytes[2 * i + 1] = h >> 8;
  }
  return encodeBase64(bytes);
}

/** Decodes `encodeVectorB64` output; throws RangeError unless it holds exactly `dim` values. */
export function decodeVectorB64(b64: string, dim: number): Float32Array {
  const bytes = decodeBase64(b64);
  if (bytes.length !== dim * 2) {
    throw new RangeError(`vector: ${bytes.length / 2} values, expected ${dim}`);
  }
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    out[i] = f16ToF32((bytes[2 * i] as number) | ((bytes[2 * i + 1] as number) << 8));
  }
  return out;
}
