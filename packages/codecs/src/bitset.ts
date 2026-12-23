/**
 * Packed bit arrays, LSB-first: bit `i` is `(bytes[i >> 3] >> (i & 7)) & 1`. Used for the
 * per-posting title bits of a postings segment (doc 04 §7.4) and for flag sets.
 */

/** Pack truthy values into `ceil(n / 8)` bytes. */
export function packBits(bits: ArrayLike<boolean | number>): Uint8Array {
  const out = new Uint8Array((bits.length + 7) >>> 3);
  for (let i = 0; i < bits.length; i++) {
    if (bits[i]) out[i >>> 3] = (out[i >>> 3] as number) | (1 << (i & 7));
  }
  return out;
}

/** Read bit `i`. Out-of-range bits read as 0. */
export function getBit(bytes: Uint8Array, i: number): 0 | 1 {
  return (((bytes[i >>> 3] ?? 0) >>> (i & 7)) & 1) as 0 | 1;
}

/** Unpack `n` bits into a Uint8Array of 0/1. */
export function unpackBits(bytes: Uint8Array, n: number): Uint8Array {
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = getBit(bytes, i);
  return out;
}
