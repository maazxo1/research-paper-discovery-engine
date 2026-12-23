import { ByteReader, ByteWriter, decodeF16Array, encodeF16Array } from "@rpde/codecs";
import { HEADER_BYTES, Kind } from "./constants.js";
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

// ---- centroids (kind 8, hot set) ------------------------------------------------------------
// Kind 7 (a PCA projection) was retired by ADR-027: probing and rescoring use the full vector.

export interface Centroids {
  readonly k: number;
  /** Vector dimension D (the embedding's full dimension, 1024 for bge-m3). */
  readonly dim: number;
  /** Per-centroid int8 scale (value ≈ c · scale). */
  readonly scale: Float32Array;
  /** Int8 centroids, row-major [K × D]. */
  readonly c: Int8Array;
  /** Cluster `i` holds doc ids `firstDoc[i] … firstDoc[i+1] − 1` (cluster-major ids, §2.2). */
  readonly firstDoc: Uint32Array;
}

export function writeCentroids(cs: Centroids): Uint8Array {
  const { k, dim } = cs;
  if (cs.scale.length !== k || cs.c.length !== k * dim || cs.firstDoc.length !== k + 1) {
    throw new RangeError("centroids: shape mismatch");
  }
  if (dim > 0xffff) throw new RangeError("centroids: dim over u16");
  if (cs.firstDoc[0] !== 0) throw new RangeError("centroids: firstDoc[0] must be 0");
  for (let i = 0; i < k; i++) {
    if ((cs.firstDoc[i + 1] as number) < (cs.firstDoc[i] as number)) {
      throw new RangeError("centroids: firstDoc not ascending");
    }
  }
  const w = new ByteWriter();
  w.u32(k);
  w.u16(dim);
  w.bytes(f16Bytes(cs.scale));
  w.bytes(new Uint8Array(cs.c.buffer, cs.c.byteOffset, cs.c.byteLength));
  for (const d of cs.firstDoc) w.u32(d);
  // Stored raw: int8 centroids barely compress, and inflating them costs CPU (doc 04 §3).
  return writeFile(Kind.centroids, k, w.finish());
}

export function readCentroids(file: Uint8Array, opts: ReadOptions = {}): Centroids {
  const { header, payload } = openFile(file, Kind.centroids, opts);
  return guard("centroids", () => {
    const r = new ByteReader(payload);
    const k = r.u32();
    const dim = r.u16();
    check(k === header.itemCount, "centroids: k != item_count");
    check(payload.length === 6 + 2 * k + k * dim + 4 * (k + 1), "centroids: payload size");
    const scale = readF16(r, k);
    const c = new Int8Array(payload.slice(r.pos, r.pos + k * dim).buffer);
    r.pos += k * dim;
    const firstDoc = new Uint32Array(k + 1);
    for (let i = 0; i <= k; i++) firstDoc[i] = r.u32();
    check(firstDoc[0] === 0, "centroids: firstDoc[0]");
    for (let i = 0; i < k; i++) {
      check((firstDoc[i + 1] as number) >= (firstDoc[i] as number), "centroids: firstDoc order");
    }
    return { k, dim, scale, c, firstDoc };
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

/** Bytes of a cluster file holding `n` docs (header included): lets a reader budget its
 * probes from `firstDoc` before fetching anything. */
export function clusterFileBytes(n: number): number {
  return HEADER_BYTES + 4 + n * CODE_BYTES;
}

/**
 * Build `vec/k{c}.bin`: `u32 n`, `u8 codes[n×128]` (bit i of the full vector set when
 * v[i] > 0, LSB-first). Doc ids are implicit (`firstDoc[c] + i`). Stored uncompressed:
 * sign codes do not compress, and a view over the fetched bytes avoids any copy.
 */
export function writeCluster(codes: Uint8Array): Uint8Array {
  if (codes.length % CODE_BYTES !== 0) throw new RangeError("cluster: shape mismatch");
  const n = codes.length / CODE_BYTES;
  const w = new ByteWriter(4 + codes.length);
  w.u32(n);
  w.bytes(codes);
  return writeFile(Kind.cluster, n, w.finish());
}

/** A zero-copy view over a cluster file (copies only when the bytes are misaligned). */
export class ClusterReader {
  readonly n: number;
  /** Codes as 32-bit words: vector i occupies words [i·32, i·32 + 32). */
  readonly codes: Uint32Array;

  constructor(file: Uint8Array, opts: ReadOptions = {}) {
    const { header, payload } = openFile(file, Kind.cluster, opts);
    const n = header.itemCount;
    check(payload.length === 4 + n * CODE_BYTES, "cluster: payload size");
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
    this.codes = view(payload, 4, n * CODE_WORDS, Uint32Array, 4);
  }

  /** The bytes of vector `i`'s code (a view, LSB-first bit order). */
  codeBytes(i: number): Uint8Array {
    check(i >= 0 && i < this.n, `cluster vector ${i} out of range`);
    return new Uint8Array(this.codes.buffer, this.codes.byteOffset + i * CODE_BYTES, CODE_BYTES);
  }
}

type View<T> = new (buffer: ArrayBufferLike, byteOffset: number, length: number) => T;

function view<T extends Uint32Array>(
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
