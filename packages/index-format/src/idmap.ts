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
/** `10.1145/ABC` or `https://doi.org/10.1145/abc` → `10.1145/abc`. */
export function normalizeDoi(doi: string): string {
  return doi
    .trim()
    .toLowerCase()
    .replace(/^(https?:\/\/(dx\.)?doi\.org\/|doi:)/, "");
}

/** `arXiv:2401.01234v3` → `2401.01234` (versions map to the same paper). */
export function normalizeArxiv(id: string): string {
  return id
    .trim()
    .toLowerCase()
    .replace(/^arxiv:/, "")
    .replace(/v\d+$/, "");
}

/** Submission month of a new-style arXiv id as months since year 0, or null (old-style ids). */
export function arxivMonth(id: string): number | null {
  const m = /^(\d{2})(\d{2})\.\d{4,5}$/.exec(normalizeArxiv(id));
  if (m === null) return null;
  const month = Number(m[2]);
  return month >= 1 && month <= 12 ? (2000 + Number(m[1])) * 12 + month - 1 : null;
}

export const idKey = {
  doi(doi: string): bigint {
    return termHash(`doi:${normalizeDoi(doi)}`);
  },
  arxiv(id: string): bigint {
    return termHash(`arxiv:${normalizeArxiv(id)}`);
  },
  /** Semantic Scholar corpus id (LitSearch papers without any other id). */
  s2(corpusId: number): bigint {
    if (!Number.isSafeInteger(corpusId) || corpusId <= 0) throw new RangeError("bad S2 id");
    return termHash(`s2:${corpusId}`);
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

export interface PaperIds {
  readonly openalexId: number;
  readonly arxivId: string;
  readonly doi: string;
  readonly s2CorpusId: number;
}

/**
 * The public key of a paper (doc 07 §1): the first id it has of OpenAlex, arXiv, DOI and
 * Semantic Scholar, in that order. Empty when it has none (the builder gates on that).
 */
export function paperKey(ids: PaperIds): string {
  if (ids.openalexId > 0) return `oa:W${ids.openalexId}`;
  if (ids.arxivId) return `arxiv:${normalizeArxiv(ids.arxivId)}`;
  if (ids.doi) return `doi:${normalizeDoi(ids.doi)}`;
  if (ids.s2CorpusId > 0) return `s2:${ids.s2CorpusId}`;
  return "";
}

/**
 * The id-map key for a public paper key, or null when it is malformed. Accepts the prefixed
 * forms `paperKey` writes plus what people paste: bare `W123`, DOIs and DOI URLs.
 */
export function parsePaperKey(key: string): bigint | null {
  const k = key.trim();
  if (k.length === 0 || k.length > 256) return null;
  let m = /^(?:oa:)?(?:https?:\/\/openalex\.org\/)?W(\d{1,15})$/i.exec(k);
  if (m) return Number(m[1]) > 0 ? idKey.openalex(Number(m[1])) : null;
  // New-style (2401.01234) and old-style (hep-th/9901001, math.AG/0101001) arXiv ids.
  m = /^arxiv:(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?\/\d{7})(v\d+)?$/i.exec(k);
  if (m) return idKey.arxiv(m[1] as string);
  m = /^s2:(\d{1,15})$/i.exec(k);
  if (m) return Number(m[1]) > 0 ? idKey.s2(Number(m[1])) : null;
  if (/^(doi:|https?:\/\/(dx\.)?doi\.org\/)?10\.\d{4,9}\/\S+$/i.test(k)) return idKey.doi(k);
  return null;
}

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
