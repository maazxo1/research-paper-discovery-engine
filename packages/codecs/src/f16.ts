/**
 * IEEE 754 binary16 ("half", f16) <-> binary32 conversion, round-to-nearest-even, matching
 * numpy's float32 -> float16 cast (the pipeline writes vectors and the projection with
 * numpy; the Worker reads them). Inputs to `f32ToF16` are first rounded to float32, so the
 * result equals numpy's `np.float16(np.float32(x))`. NaN payloads keep the quiet bit.
 */

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** Encode one number as f16 bits (a u16). */
export function f32ToF16(x: number): number {
  f32[0] = x;
  const b = u32[0] as number;
  const sign = (b >>> 16) & 0x8000;
  const exp = (b >>> 23) & 0xff;
  let mant = b & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant !== 0 ? 0x200 | (mant >>> 13) : 0);
  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00; // overflow -> infinity
  if (e <= 0) {
    // subnormal f16 (or zero): value = m * 2^-24
    if (exp === 0) return sign; // f32 zero/subnormal is far below the f16 range
    mant |= 0x800000;
    const shift = 14 - e;
    if (shift > 24) return sign;
    let half = mant >>> shift;
    const rem = mant & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    if (rem > halfway || (rem === halfway && (half & 1) === 1)) half++;
    return sign | half; // a carry into bit 10 correctly yields the smallest normal
  }
  let half = (e << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (half & 1) === 1)) half++; // carry may reach inf: correct
  return sign | half;
}

/** Decode f16 bits to a number (exact: every f16 is representable in f32). */
export function f16ToF32(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return sign * m * 2 ** -24;
  if (e === 0x1f) return m !== 0 ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * (1 + m / 1024) * 2 ** (e - 15);
}

/** Decode a whole f16 array (e.g. the 1024x128 projection) into `out`. */
export function decodeF16Array(src: Uint16Array, out = new Float32Array(src.length)): Float32Array {
  if (out.length < src.length) throw new RangeError("output too small");
  for (let i = 0; i < src.length; i++) out[i] = f16ToF32(src[i] as number);
  return out;
}

/** Encode a float array as f16 bits. */
export function encodeF16Array(src: ArrayLike<number>): Uint16Array {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = f32ToF16(src[i] as number);
  return out;
}
