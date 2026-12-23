import { ByteWriter, termHash } from "@rpde/codecs";
import { Kind } from "./constants.js";
import { check } from "./errors.js";
import { openFile, type ReadOptions, writeFile } from "./header.js";

/**
 * External id → doc id (kind 11, doc 04 §10). Keys are xxh64 of a normalised, prefixed id;
 * the bucket file is the key's high byte (256 files). Payload: `u64 key[n]` ascending, then
 * `u32 doc[n]`. A hit can be a 64-bit collision in principle, so callers confirm it against
 * the doc record.
 */
export const idKey = {
  /** `10.1145/ABC` or `https://doi.org/10.1145/abc` → `doi:10.1145/abc`. */
  doi(doi: string): bigint {
    const d = doi
      .trim()
      .toLowerCase()
      .replace(/^(https?:\/\/(dx\.)?doi\.org\/|doi:)/, "");
    return termHash(`doi:${d}`);
  },
  /** `arXiv:2401.01234v3` → `arxiv:2401.01234` (versions map to the same paper). */
  arxiv(id: string): bigint {
    const a = id
      .trim()
      .toLowerCase()
      .replace(/^arxiv:/, "")
      .replace(/v\d+$/, "");
    return termHash(`arxiv:${a}`);
  },
  /** OpenAlex work id, `W2741809807` or its number. */
  openalex(id: string | number): bigint {
    const n =
      typeof id === "number"
        ? id
        : Number(
            String(id)
              .trim()
              .replace(/^.*\/?W/i, ""),
          );
    if (!Number.isSafeInteger(n) || n <= 0) throw new RangeError(`bad OpenAlex id ${id}`);
    return termHash(`oa:W${n}`);
  },
} as const;

/** Bucket (file) of a key: its high byte. */
export function idBucket(key: bigint): number {
  return Number((key >> 56n) & 0xffn);
}

export function writeIdMap(entries: readonly { key: bigint; doc: number }[]): Uint8Array {
  const sorted = [...entries].sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
  const w = new ByteWriter(12 * sorted.length);
  for (let i = 0; i < sorted.length; i++) {
    const e = sorted[i] as { key: bigint; doc: number };
    if (i > 0 && (sorted[i - 1] as { key: bigint }).key === e.key) {
      throw new RangeError(`duplicate id key ${e.key.toString(16)}`);
    }
    w.u32(Number(e.key & 0xffffffffn));
    w.u32(Number(e.key >> 32n));
  }
  for (const e of sorted) {
    if (!Number.isInteger(e.doc) || e.doc < 0 || e.doc > 0xffffffff) throw new RangeError("doc id");
    w.u32(e.doc);
  }
  return writeFile(Kind.idmap, sorted.length, w.finish());
}

export class IdMapReader {
  readonly count: number;
  private readonly p: Uint8Array;

  constructor(file: Uint8Array, opts: ReadOptions = {}) {
    const { header, payload } = openFile(file, Kind.idmap, opts);
    check(payload.length === 12 * header.itemCount, "idmap payload size");
    this.count = header.itemCount;
    this.p = payload;
  }

  private u32(at: number): number {
    const p = this.p;
    return (
      ((p[at] as number) |
        ((p[at + 1] as number) << 8) |
        ((p[at + 2] as number) << 16) |
        ((p[at + 3] as number) << 24)) >>>
      0
    );
  }

  /** Doc id for a key, or -1. */
  lookup(key: bigint): number {
    const qlo = Number(key & 0xffffffffn);
    const qhi = Number((key >> 32n) & 0xffffffffn);
    let lo = 0;
    let hi = this.count - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const mhi = this.u32(8 * mid + 4);
      const mlo = this.u32(8 * mid);
      if (mhi < qhi || (mhi === qhi && mlo < qlo)) lo = mid + 1;
      else if (mhi > qhi || mlo > qlo) hi = mid - 1;
      else return this.u32(8 * this.count + 4 * mid);
    }
    return -1;
  }
}
