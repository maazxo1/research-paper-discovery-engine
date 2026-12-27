/** Pure parts of the storage experiments (doc 08 §6): changed impact tables, sizes, metrics. */
import { ByteWriter, deltaEncode, encodeBP128, writeVarint } from "@rpde/codecs";
import type { ImpactTable } from "@rpde/index-builder/lexical";

/** Impacts on `2^bits - 1` levels over the range the index covers with 255. */
export function quantised(t: ImpactTable, bits: number): Float32Array {
  const levels = 2 ** bits - 1;
  const scale = (t.impactScale * 255) / levels;
  return t.impact.map((x) => Math.min(levels, Math.max(1, Math.round(x / scale))));
}

/** The table after static pruning: terms in more than `threshold` papers keep their `keep`
 * highest impacts, ties to the lower doc id, as the index builder does. */
export function pruned(t: ImpactTable, threshold: number, keep: number): ImpactTable {
  const offsets = new Uint32Array(t.offsets.length);
  const kept: Uint32Array[] = [];
  let n = 0;
  for (let i = 0; i + 1 < t.offsets.length; i++) {
    const s = t.offsets[i] as number;
    const e = t.offsets[i + 1] as number;
    let at = Uint32Array.from({ length: e - s }, (_, j) => s + j);
    if (e - s > threshold) {
      // Stable, and postings are in doc order, so ties keep the lower doc id.
      at = at
        .sort((a, b) => (t.quantized[b] as number) - (t.quantized[a] as number) || a - b)
        .slice(0, keep)
        .sort();
    }
    kept.push(at);
    n += at.length;
    offsets[i + 1] = n;
  }
  const from = new Uint32Array(n);
  let p = 0;
  for (const k of kept) {
    from.set(k, p);
    p += k.length;
  }
  const pick = <T extends Uint8Array | Uint32Array | Float32Array>(src: T, out: T): T => {
    for (let i = 0; i < n; i++) out[i] = src[from[i] as number] as number;
    return out;
  };
  return {
    ...t,
    offsets,
    docs: pick(t.docs, new Uint32Array(n)),
    impact: pick(t.impact, new Float32Array(n)),
    quantized: pick(t.quantized, new Uint8Array(n)),
    inTitle: pick(t.inTitle, new Uint8Array(n)),
  };
}

/**
 * Bytes of all posting lists laid out as the index does (doc 04 §7.4): per term, segments of
 * equal impact, best first, each a BP128 run of ascending doc-id gaps. Title bits are left out;
 * they take the same room in every variant. `newId` renumbers the documents.
 */
export function postingBytes(
  t: Pick<ImpactTable, "offsets" | "docs">,
  level: ArrayLike<number>,
  newId?: Uint32Array,
): { bytes: number; segments: number } {
  let w = new ByteWriter();
  let bytes = 0;
  let segments = 0;
  for (let i = 0; i + 1 < t.offsets.length; i++) {
    const s = t.offsets[i] as number;
    const e = t.offsets[i + 1] as number;
    if (s === e) continue;
    // One sortable number per posting: impact descending, then doc id ascending.
    const keys = new Float64Array(e - s);
    for (let j = s; j < e; j++) {
      const d = t.docs[j] as number;
      keys[j - s] = (65535 - (level[j] as number)) * 2 ** 32 + (newId ? (newId[d] as number) : d);
    }
    keys.sort();
    let from = 0;
    while (from < keys.length) {
      const l = Math.floor((keys[from] as number) / 2 ** 32);
      let to = from + 1;
      while (to < keys.length && Math.floor((keys[to] as number) / 2 ** 32) === l) to++;
      const ids = Uint32Array.from(keys.subarray(from, to), (k) => k - l * 2 ** 32);
      writeVarint(w, 65535 - l);
      writeVarint(w, ids.length);
      encodeBP128(deltaEncode(ids), w);
      segments++;
      from = to;
    }
    if (w.length > 1 << 20) {
      bytes += w.length;
      w = new ByteWriter();
    }
  }
  return { bytes: bytes + w.length, segments };
}

/** Repeatable pseudo-random numbers in [0, 1) (mulberry32). */
function random(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let x = Math.imul(s ^ (s >>> 15), 1 | s);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 2 ** 32;
  };
}

/** A repeatable random order of 0..n-1 (Fisher-Yates). */
export function shuffled(n: number, seed: number): Uint32Array {
  const a = Uint32Array.from({ length: n }, (_, i) => i);
  const next = random(seed);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(next() * (i + 1));
    [a[i], a[j]] = [a[j] as number, a[i] as number];
  }
  return a;
}

/** Binary-gain metrics, as `rpde eval litsearch` computes them. */
export function score(ranked: ArrayLike<number>, gold: ReadonlySet<number>) {
  let hits = 0;
  let dcg = 0;
  for (let r = 0; r < Math.min(20, ranked.length); r++) {
    if (!gold.has(ranked[r] as number)) continue;
    hits++;
    if (r < 10) dcg += 1 / Math.log2(r + 2);
  }
  let ideal = 0;
  for (let r = 0; r < Math.min(10, gold.size); r++) ideal += 1 / Math.log2(r + 2);
  return { r20: hits / gold.size, ndcg10: dcg / ideal };
}

export const mean = (xs: readonly number[]): number =>
  xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
export const quantile = (xs: readonly number[], q: number): number =>
  [...xs].sort((a, b) => a - b)[Math.floor(q * (xs.length - 1))] ?? 0;

/** 95% bootstrap interval of the mean paired difference `a - b` (2,000 fixed draws). */
export function pairedInterval(a: readonly number[], b: readonly number[]): [number, number] {
  const d = a.map((x, i) => x - (b[i] as number));
  const next = random(58);
  const means = Array.from({ length: 2000 }, () =>
    mean(d.map(() => d[Math.floor(next() * d.length)] as number)),
  );
  return [quantile(means, 0.025), quantile(means, 0.975)];
}
