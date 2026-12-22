/**
 * Vector kernels for the IVF index: binary codes (Hamming) and int8 rescoring.
 * Spec: docs/04-storage-and-index-format.md §8. All functions are allocation-free.
 */

/** Population count of a 32-bit integer (SWAR). */
export function popcount32(x: number): number {
  let v = x >>> 0;
  v -= (v >>> 1) & 0x55555555;
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  v = (v + (v >>> 4)) & 0x0f0f0f0f;
  return Math.imul(v, 0x01010101) >>> 24;
}

/** Hamming distance between two codes of `words` 32-bit words at the given word offsets. */
export function hamming(
  a: Uint32Array,
  aOff: number,
  b: Uint32Array,
  bOff: number,
  words: number,
): number {
  let d = 0;
  for (let i = 0; i < words; i++) {
    d += popcount32((a[aOff + i] as number) ^ (b[bOff + i] as number));
  }
  return d;
}

/** Sign-binarises a float vector into `out` (bit i set ⇔ v[i] > 0), LSB-first per word. */
export function binarize(v: ArrayLike<number>, out: Uint32Array, outOff = 0): void {
  const words = Math.ceil(v.length / 32);
  for (let w = 0; w < words; w++) {
    let word = 0;
    for (let bit = 0; bit < 32; bit++) {
      const i = w * 32 + bit;
      if (i < v.length && (v[i] as number) > 0) word |= 1 << bit;
    }
    out[outOff + w] = word >>> 0;
  }
}

/** Dot product of two int8 vectors of length `dim`. */
export function dotI8(a: Int8Array, aOff: number, b: Int8Array, bOff: number, dim: number): number {
  let s = 0;
  for (let i = 0; i < dim; i++) s += (a[aOff + i] as number) * (b[bOff + i] as number);
  return s;
}

/**
 * Symmetric int8 quantisation: returns the scale such that v ≈ q · scale.
 * Writes `dim` values into `out[outOff…]`.
 */
export function quantizeI8(v: ArrayLike<number>, out: Int8Array, outOff = 0): number {
  let maxAbs = 0;
  for (let i = 0; i < v.length; i++) maxAbs = Math.max(maxAbs, Math.abs(v[i] as number));
  const scale = maxAbs === 0 ? 1 : maxAbs / 127;
  for (let i = 0; i < v.length; i++) out[outOff + i] = Math.round((v[i] as number) / scale);
  return scale;
}

/** Dense float matrix–vector product: out = Wᵀ·x, with W row-major [rows × cols], x of length rows. */
export function matTVec(
  w: Float32Array,
  rows: number,
  cols: number,
  x: Float32Array,
  out: Float32Array,
): void {
  out.fill(0, 0, cols);
  for (let r = 0; r < rows; r++) {
    const xr = x[r] as number;
    if (xr === 0) continue;
    const base = r * cols;
    for (let c = 0; c < cols; c++) out[c] = (out[c] as number) + (w[base + c] as number) * xr;
  }
}
