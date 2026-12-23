import { ByteReader, ByteWriter, decodeF16Array, encodeF16Array, f16ToF32 } from "@rpde/codecs";
import { Kind } from "./constants.js";
import { check, guard } from "./errors.js";
import { openFile, type ReadOptions, writeFile } from "./header.js";

/**
 * IVF vector files (doc 04 §8). Typed-array views assume a little-endian host, true of every
 * platform Workers, Node and browsers run on; `assertLittleEndian` makes that explicit.
 */
export function assertLittleEndian(): void {
  check(new Uint8Array(Uint32Array.of(1).buffer)[0] === 1, "big-endian hosts are not supported");
}

function f16Bytes(values: ArrayLike<number>): Uint8Array {
  const h = encodeF16Array(values);
  return new Uint8Array(h.buffer, h.byteOffset, h.byteLength);
}

/** Read `n` f16 values at the reader position into f32 (copying; alignment-safe). */
function readF16(r: ByteReader, n: number): Float32Array {
  check(r.pos + 2 * n <= r.bytes.length, "f16 array runs past end");
  const h = new Uint16Array(n);
  for (let i = 0; i < n; i++) h[i] = r.u16();
  return decodeF16Array(h);
}

// ---- projection (kind 7, hot set) -----------------------------------------------------------

export interface Projection {
  /** Input dimension D (e.g. 1024). */
  readonly dim: number;
  /** Output dimension D' (128). */
  readonly projDim: number;
  /** Mean subtracted before projecting, length D. */
  readonly mean: Float32Array;
  /** Row-major [D × D'] (use with `matTVec(w, D, D', x − mean, out)`). */
  readonly w: Float32Array;
}

export function writeProjection(p: Projection): Uint8Array {
  if (p.mean.length !== p.dim || p.w.length !== p.dim * p.projDim) {
    throw new RangeError("projection: shape mismatch");
  }
  if (p.dim > 0xffff || p.projDim > 0xffff) throw new RangeError("projection: dims over u16");
  const w = new ByteWriter();
  w.u16(p.dim);
  w.u16(p.projDim);
  w.bytes(f16Bytes(p.mean));
  w.bytes(f16Bytes(p.w));
  return writeFile(Kind.proj, 1, w.finish(), { deflate: true });
}

export function readProjection(file: Uint8Array, opts: ReadOptions = {}): Projection {
  const { header, payload } = openFile(file, Kind.proj, opts);
  check(header.itemCount === 1, "projection: item_count must be 1");
  return guard("projection", () => {
    const r = new ByteReader(payload);
    const dim = r.u16();
    const projDim = r.u16();
    check(payload.length === 4 + 2 * (dim + dim * projDim), "projection: payload size");
    const mean = readF16(r, dim);
    const w = readF16(r, dim * projDim);
    return { dim, projDim, mean, w };
  });
}

// ---- centroids (kind 8, hot set) ------------------------------------------------------------

export interface Centroids {
  readonly k: number;
  readonly projDim: number;
  /** Per-centroid int8 scale (value ≈ c · scale). */
  readonly scale: Float32Array;
  /** Int8 centroids, row-major [K × D']. */
  readonly c: Int8Array;
  /** Cluster `i` holds doc ids `firstDoc[i] … firstDoc[i+1] − 1` (cluster-major ids, §2.2). */
  readonly firstDoc: Uint32Array;
}

export function writeCentroids(cs: Centroids): Uint8Array {
  const { k, projDim } = cs;
  if (cs.scale.length !== k || cs.c.length !== k * projDim || cs.firstDoc.length !== k + 1) {
    throw new RangeError("centroids: shape mismatch");
  }
  if (cs.firstDoc[0] !== 0) throw new RangeError("centroids: firstDoc[0] must be 0");
  for (let i = 0; i < k; i++) {
    if ((cs.firstDoc[i + 1] as number) < (cs.firstDoc[i] as number)) {
      throw new RangeError("centroids: firstDoc not ascending");
    }
  }
  const w = new ByteWriter();
  w.u32(k);
  w.u16(projDim);
  w.bytes(f16Bytes(cs.scale));
  w.bytes(new Uint8Array(cs.c.buffer, cs.c.byteOffset, cs.c.byteLength));
  for (const d of cs.firstDoc) w.u32(d);
  return writeFile(Kind.centroids, k, w.finish(), { deflate: true });
}

export function readCentroids(file: Uint8Array, opts: ReadOptions = {}): Centroids {
  const { header, payload } = openFile(file, Kind.centroids, opts);
  return guard("centroids", () => {
    const r = new ByteReader(payload);
    const k = r.u32();
    const projDim = r.u16();
    check(k === header.itemCount, "centroids: k != item_count");
    check(payload.length === 6 + 2 * k + k * projDim + 4 * (k + 1), "centroids: payload size");
    const scale = readF16(r, k);
    const c = new Int8Array(payload.slice(r.pos, r.pos + k * projDim).buffer);
    r.pos += k * projDim;
    const firstDoc = new Uint32Array(k + 1);
    for (let i = 0; i <= k; i++) firstDoc[i] = r.u32();
    check(firstDoc[0] === 0, "centroids: firstDoc[0]");
    for (let i = 0; i < k; i++) {
      check((firstDoc[i + 1] as number) >= (firstDoc[i] as number), "centroids: firstDoc order");
    }
    return { k, projDim, scale, c, firstDoc };
  });
}

/** The cluster that holds `doc` (binary search over the firstDoc ranges), or -1. */
export function clusterOf(firstDoc: Uint32Array, doc: number): number {
  const k = firstDoc.length - 1;
  if (k <= 0 || doc < 0 || doc >= (firstDoc[k] as number)) return -1;
  let lo = 0;
  let hi = k - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >>> 1;
    if ((firstDoc[mid] as number) <= doc) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// ---- cluster files (kind 9, per search) -----------------------------------------------------

export const CODE_BYTES = 128; // 1024-bit sign codes
export const CODE_WORDS = CODE_BYTES / 4;

export interface ClusterData {
  readonly projDim: number;
  /** n × 128 bytes of sign codes (bit i of the full vector, LSB-first per 32-bit word). */
  readonly codes: Uint8Array;
  /** n × D' int8 projected vectors. */
  readonly v: Int8Array;
  /** n per-vector int8 scales. */
  readonly scale: ArrayLike<number>;
}

/**
 * Build `vec/k{c}.bin`: `u32 n`, `u8 codes[n×128]`, `i8 v[n×D']`, `f16 scale[n]`. Doc ids are
 * implicit (`firstDoc[c] + i`). Stored uncompressed: codes and int8 values barely compress,
 * and views over the fetched bytes avoid any copy on the search path.
 */
export function writeCluster(d: ClusterData): Uint8Array {
  const n = d.scale.length;
  if (d.codes.length !== n * CODE_BYTES || d.v.length !== n * d.projDim) {
    throw new RangeError("cluster: shape mismatch");
  }
  const w = new ByteWriter(4 + n * (CODE_BYTES + d.projDim + 2));
  w.u32(n);
  w.bytes(d.codes);
  w.bytes(new Uint8Array(d.v.buffer, d.v.byteOffset, d.v.byteLength));
  w.bytes(f16Bytes(d.scale));
  return writeFile(Kind.cluster, n, w.finish());
}

/** Zero-copy views over a cluster file (copies only when the bytes are misaligned). */
export class ClusterReader {
  readonly n: number;
  /** Codes as 32-bit words: vector i occupies words [i·32, i·32 + 32). Use with `hamming`. */
  readonly codes: Uint32Array;
  readonly v: Int8Array;
  private readonly scaleBits: Uint16Array;

  constructor(
    file: Uint8Array,
    readonly projDim: number,
    opts: ReadOptions = {},
  ) {
    const { header, payload } = openFile(file, Kind.cluster, opts);
    const n = header.itemCount;
    check(payload.length === 4 + n * (CODE_BYTES + projDim + 2), "cluster: payload size");
    check(
      ((payload[0] as number) |
        ((payload[1] as number) << 8) |
        ((payload[2] as number) << 16) |
        ((payload[3] as number) << 24)) >>>
        0 ===
        n,
      "cluster: n != item_count",
    );
    this.n = n;
    const codesAt = 4;
    const vAt = codesAt + n * CODE_BYTES;
    const scaleAt = vAt + n * projDim;
    this.codes = view(payload, codesAt, n * CODE_WORDS, Uint32Array, 4);
    this.v = new Int8Array(payload.buffer, payload.byteOffset + vAt, n * projDim);
    this.scaleBits = view(payload, scaleAt, n, Uint16Array, 2);
  }

  /** The int8 scale of vector `i`. */
  scale(i: number): number {
    const h = this.scaleBits[i];
    check(h !== undefined, `cluster vector ${i} out of range`);
    return f16ToF32(h);
  }
}

type View<T> = new (buffer: ArrayBufferLike, byteOffset: number, length: number) => T;

function view<T extends Uint32Array | Uint16Array>(
  bytes: Uint8Array,
  at: number,
  length: number,
  Ctor: View<T> & { BYTES_PER_ELEMENT: number },
  align: number,
): T {
  const abs = bytes.byteOffset + at;
  if (abs % align === 0) return new Ctor(bytes.buffer, abs, length);
  const copy = bytes.slice(at, at + length * Ctor.BYTES_PER_ELEMENT);
  return new Ctor(copy.buffer, 0, length);
}
