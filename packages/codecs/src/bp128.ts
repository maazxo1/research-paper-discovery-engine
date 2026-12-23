import { ByteReader, type ByteWriter } from "./bytes.js";
import { readVarint, writeVarint } from "./varint.js";

/**
 * BP128: unsigned 32-bit integers in groups of 128. Each full group is a `u8` bit width `b`
 * followed by exactly `16·b` bytes of LSB-first packed values; the trailing partial group
 * (< 128 values) is varint-encoded. The count is stored by the caller.
 * Spec: docs/04-storage-and-index-format.md §3.
 */
export const BP128_GROUP = 128;

function bitWidth(max: number): number {
  return max === 0 ? 0 : 32 - Math.clz32(max);
}

/** Encodes `values` (each 0 ≤ v < 2^32) into `w`. Builder-side; clarity over speed. */
export function encodeBP128(values: ArrayLike<number>, w: ByteWriter): void {
  const n = values.length;
  const full = n - (n % BP128_GROUP);
  for (let g = 0; g < full; g += BP128_GROUP) {
    let max = 0;
    for (let i = g; i < g + BP128_GROUP; i++) {
      const v = values[i] as number;
      if (v < 0 || v > 0xffffffff || !Number.isInteger(v)) {
        throw new RangeError(`encodeBP128: value out of u32 range at ${i}`);
      }
      if (v > max) max = v;
    }
    const b = bitWidth(max);
    w.u8(b);
    if (b === 0) continue;
    // Float accumulator: holds < 2^(b+8) ≤ 2^40, exact in doubles.
    let acc = 0;
    let accBits = 0;
    for (let i = g; i < g + BP128_GROUP; i++) {
      acc += (values[i] as number) * 2 ** accBits;
      accBits += b;
      while (accBits >= 8) {
        w.u8(acc % 256);
        acc = Math.floor(acc / 256);
        accBits -= 8;
      }
    }
    // 128·b bits is always a whole number of bytes, so nothing is left over.
  }
  for (let i = full; i < n; i++) writeVarint(w, values[i] as number);
}

/**
 * Decodes `count` integers starting at `offset` into `out[outOffset…]`.
 * Returns the byte offset just past the encoded data. Runtime hot path: no allocation.
 * Throws RangeError instead of reading past `bytes` (pass a subarray to bound a segment),
 * so corrupt input fails loudly rather than decoding as zeros.
 */
export function decodeBP128(
  bytes: Uint8Array,
  offset: number,
  count: number,
  out: Uint32Array,
  outOffset = 0,
): number {
  if (!Number.isInteger(count) || count < 0 || outOffset + count > out.length) {
    throw new RangeError(`decodeBP128: bad count ${count} for output of ${out.length}`);
  }
  let p = offset;
  let o = outOffset;
  const full = count - (count % BP128_GROUP);
  for (let g = 0; g < full; g += BP128_GROUP) {
    if (p >= bytes.length) throw new RangeError("decodeBP128: read past end");
    const b = bytes[p++] as number;
    if (b === 0) {
      out.fill(0, o, o + BP128_GROUP);
      o += BP128_GROUP;
      continue;
    }
    if (b > 32) throw new RangeError(`decodeBP128: invalid bit width ${b}`);
    if (p + 16 * b > bytes.length) throw new RangeError("decodeBP128: read past end");
    if (b <= 24) {
      // Fast path: the 32-bit buffer never overflows (bits ≤ 23 before each byte shift).
      const mask = (1 << b) - 1;
      let buf = 0;
      let bits = 0;
      for (let i = 0; i < BP128_GROUP; i++) {
        while (bits < b) {
          buf |= (bytes[p++] as number) << bits;
          bits += 8;
        }
        out[o++] = buf & mask;
        buf >>>= b;
        bits -= b;
      }
    } else {
      // Rare wide path (gaps ≥ 2^24): float arithmetic.
      const pow = 2 ** b;
      let buf = 0;
      let bits = 0;
      for (let i = 0; i < BP128_GROUP; i++) {
        while (bits < b) {
          buf += (bytes[p++] as number) * 2 ** bits;
          bits += 8;
        }
        out[o++] = buf % pow;
        buf = Math.floor(buf / pow);
        bits -= b;
      }
    }
  }
  if (count > full) {
    const r = new ByteReader(bytes, p);
    for (let i = full; i < count; i++) out[o++] = readVarint(r);
    p = r.pos;
  }
  return p;
}

/** In-place gap encoding of an ascending list: [a, b, c] → [a, b−a, c−b]. */
export function deltaEncode(sorted: Uint32Array): Uint32Array {
  for (let i = sorted.length - 1; i > 0; i--) {
    const cur = sorted[i] as number;
    const prev = sorted[i - 1] as number;
    if (cur < prev) throw new RangeError("deltaEncode: input not ascending");
    sorted[i] = cur - prev;
  }
  return sorted;
}

/** In-place prefix sum over `out[start, start+count)` (inverse of {@link deltaEncode}). */
export function prefixSum(out: Uint32Array, start: number, count: number): void {
  let acc = 0;
  for (let i = start; i < start + count; i++) {
    acc = (acc + (out[i] as number)) >>> 0;
    out[i] = acc;
  }
}
