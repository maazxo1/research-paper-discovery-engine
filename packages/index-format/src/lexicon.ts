import {
  ByteReader,
  ByteWriter,
  decodeBP128,
  deltaEncode,
  encodeBP128,
  getBit,
  packBits,
  prefixSum,
  readVarint,
  writeVarint,
} from "@rpde/codecs";
import { Kind, NO_TAIL, PACK_ENTRY_BYTES } from "./constants.js";
import { check, FormatError, guard } from "./errors.js";
import { openFile, type ReadOptions, writeFile } from "./header.js";

/**
 * Impact-ordered postings (doc 04 §7.4–7.5). A posting list (a term's head, or its tail) is:
 *
 *   varint n_segments
 *   repeat (strictly descending impact):
 *     u8 impact · varint count · BP128 delta-coded ascending doc ids · u8 title_bits[⌈count/8⌉]
 *
 * Score-at-a-time evaluation reads segments in this order and can stop early (§7.6).
 */
export interface Segment {
  /** Quantised impact, 1–255. */
  readonly impact: number;
  /** Ascending doc ids. */
  readonly docIds: ArrayLike<number>;
  /** 1 where the term occurs in the doc's title; same length as docIds. */
  readonly title: ArrayLike<boolean | number>;
}

export function encodePostingList(segments: readonly Segment[]): Uint8Array {
  const w = new ByteWriter();
  writeVarint(w, segments.length);
  let prevImpact = 256;
  for (const s of segments) {
    if (!Number.isInteger(s.impact) || s.impact < 1 || s.impact > 255) {
      throw new RangeError(`impact ${s.impact} not in 1..255`);
    }
    if (s.impact >= prevImpact) throw new RangeError("segments must have descending impact");
    if (s.docIds.length === 0) throw new RangeError("empty segment");
    if (s.title.length !== s.docIds.length) throw new RangeError("title bits length mismatch");
    prevImpact = s.impact;
    w.u8(s.impact);
    writeVarint(w, s.docIds.length);
    encodeBP128(deltaEncode(Uint32Array.from(s.docIds)), w);
    w.bytes(packBits(s.title));
  }
  return w.finish().slice();
}

/**
 * Streaming decoder over one posting list. Doc ids land in a reusable buffer, so the hot
 * path allocates only when a segment is larger than any seen before.
 *
 *   const c = new PostingCursor(bytes);
 *   while (c.next()) for (let i = 0; i < c.count; i++) use(c.docs[i], c.impact, c.inTitle(i));
 */
export class PostingCursor {
  /** Segments left to read, including the current one. */
  remaining: number;
  impact = 0;
  count = 0;
  docs: Uint32Array;
  private titleBits: Uint8Array = new Uint8Array(0);
  private readonly r: ByteReader;
  private lastImpact = 256;

  constructor(
    readonly bytes: Uint8Array,
    scratch: Uint32Array = new Uint32Array(256),
  ) {
    this.r = new ByteReader(bytes);
    this.docs = scratch;
    this.remaining = guard("posting list", () => readVarint(this.r));
  }

  /** Advance to the next segment; false at the end. Throws FormatError on corrupt data. */
  next(): boolean {
    if (this.remaining === 0) {
      if (this.r.pos !== this.bytes.length) throw new FormatError("posting list: trailing bytes");
      return false;
    }
    this.remaining--;
    guard("posting segment", () => {
      const impact = this.r.u8();
      check(impact >= 1 && impact < this.lastImpact, "segment impact order");
      const count = readVarint(this.r);
      // Each posting needs at least one bit of title data: a cheap bound against garbage.
      check(count >= 1 && count <= 8 * (this.bytes.length - this.r.pos), "segment count");
      if (this.docs.length < count)
        this.docs = new Uint32Array(Math.max(count, 2 * this.docs.length));
      this.r.pos = decodeBP128(this.bytes, this.r.pos, count, this.docs);
      prefixSum(this.docs, 0, count);
      const tb = (count + 7) >>> 3;
      check(this.r.pos + tb <= this.bytes.length, "title bits run past end");
      this.titleBits = this.bytes.subarray(this.r.pos, this.r.pos + tb);
      this.r.pos += tb;
      this.impact = impact;
      this.count = count;
      this.lastImpact = impact;
    });
    return true;
  }

  inTitle(i: number): boolean {
    return getBit(this.titleBits, i) === 1;
  }
}

/** Decode a whole posting list (tests and tooling). */
export function decodePostingList(bytes: Uint8Array): Segment[] {
  const c = new PostingCursor(bytes);
  const out: Segment[] = [];
  while (c.next()) {
    const title: number[] = [];
    for (let i = 0; i < c.count; i++) title.push(c.inTitle(i) ? 1 : 0);
    out.push({ impact: c.impact, docIds: Array.from(c.docs.subarray(0, c.count)), title });
  }
  return out;
}

export interface Posting {
  readonly doc: number;
  readonly impact: number;
  readonly title: boolean;
}

export interface SplitPostings {
  readonly head: Uint8Array;
  readonly maxImpact: number;
  /** Null when the whole list fits in the head. */
  readonly tail: Uint8Array | null;
  readonly tailMaxImpact: number;
}

function toSegments(postings: readonly Posting[]): Segment[] {
  const byImpact = new Map<number, Posting[]>();
  for (const p of postings) {
    const list = byImpact.get(p.impact);
    if (list === undefined) byImpact.set(p.impact, [p]);
    else list.push(p);
  }
  return [...byImpact.keys()]
    .sort((a, b) => b - a)
    .map((impact) => {
      const ps = (byImpact.get(impact) as Posting[]).sort((a, b) => a.doc - b.doc);
      return { impact, docIds: ps.map((p) => p.doc), title: ps.map((p) => p.title) };
    });
}

function sliceSegment(s: Segment, from: number, to: number): Segment {
  return {
    impact: s.impact,
    docIds: Array.from(s.docIds).slice(from, to),
    title: Array.from(s.title).slice(from, to),
  };
}

/**
 * Builder: group a term's postings into impact segments and split them into a head of at
 * most `headCapBytes` (the highest impacts) and a tail with the rest (§7.4). A segment that
 * straddles the cap is cut by doc count; each part stays a valid ascending segment.
 */
export function splitPostings(postings: readonly Posting[], headCapBytes: number): SplitPostings {
  if (postings.length === 0) throw new RangeError("no postings");
  const seen = new Set<number>();
  for (const p of postings) {
    if (seen.has(p.doc)) throw new RangeError(`duplicate doc ${p.doc}`);
    seen.add(p.doc);
  }
  const segments = toSegments(postings);
  const maxImpact = (segments[0] as Segment).impact;
  const whole = encodePostingList(segments);
  if (whole.length <= headCapBytes) return { head: whole, maxImpact, tail: null, tailMaxImpact: 0 };

  const head: Segment[] = [];
  let i = 0;
  for (; i < segments.length; i++) {
    const s = segments[i] as Segment;
    if (encodePostingList([...head, s]).length <= headCapBytes) {
      head.push(s);
      continue;
    }
    // Largest prefix of this segment that still fits (binary search on the doc count).
    let lo = 0;
    let hi = s.docIds.length;
    while (lo < hi) {
      const mid = (lo + hi + 1) >>> 1;
      if (encodePostingList([...head, sliceSegment(s, 0, mid)]).length <= headCapBytes) lo = mid;
      else hi = mid - 1;
    }
    if (lo > 0) head.push(sliceSegment(s, 0, lo));
    const rest = [sliceSegment(s, lo, s.docIds.length), ...segments.slice(i + 1)];
    if (head.length === 0)
      throw new RangeError(`headCapBytes ${headCapBytes} too small for one posting`);
    return {
      head: encodePostingList(head),
      maxImpact,
      tail: encodePostingList(rest),
      tailMaxImpact: (rest[0] as Segment).impact,
    };
  }
  /* c8 ignore next */
  throw new Error("unreachable: whole list exceeded the cap but every segment fit");
}

// ---- hashed packs (kind 15) -------------------------------------------------------------

export interface PackTerm {
  /** xxh64 of the term (`termHash`). */
  readonly hash: bigint;
  readonly df: number;
  readonly maxImpact: number;
  readonly head: Uint8Array;
  /** Where the rest of the list lives, if it did not fit in the head. */
  readonly tail?: {
    readonly file: number;
    readonly off: number;
    readonly len: number;
    readonly maxImpact: number;
  };
}

export interface TermEntry {
  readonly df: number;
  readonly maxImpact: number;
  readonly headOff: number;
  readonly headLen: number;
  /** NO_TAIL (0xFFFF) when the head holds the whole list. */
  readonly tailFile: number;
  readonly tailOff: number;
  readonly tailLen: number;
  readonly tailMaxImpact: number;
}

/**
 * Build `lex/h{pack}.bin`. Payload: `u32 n_terms`, `u64 term_hash[n]` ascending,
 * `n × 24-byte entries` (u32 df, u8 max_impact, u32 head_off, u32 head_len, u16 tail_file,
 * u32 tail_off, u32 tail_len, u8 tail_max_impact), then the heads. Fixed-size entries give
 * O(1) access after the binary search. Fails on a 64-bit hash collision (§7.4).
 */
export function writePack(terms: readonly PackTerm[]): Uint8Array {
  const sorted = [...terms].sort((a, b) => (a.hash < b.hash ? -1 : a.hash > b.hash ? 1 : 0));
  for (let i = 1; i < sorted.length; i++) {
    if ((sorted[i] as PackTerm).hash === (sorted[i - 1] as PackTerm).hash) {
      throw new RangeError(`term hash collision ${(sorted[i] as PackTerm).hash.toString(16)}`);
    }
  }
  const n = sorted.length;
  const w = new ByteWriter();
  w.u32(n);
  for (const t of sorted) {
    if (t.hash < 0n || t.hash > 0xffffffffffffffffn) throw new RangeError("hash not u64");
    w.u32(Number(t.hash & 0xffffffffn));
    w.u32(Number(t.hash >> 32n));
  }
  let headOff = 4 + (8 + PACK_ENTRY_BYTES) * n;
  for (const t of sorted) {
    if (!Number.isInteger(t.df) || t.df < 1 || t.df > 0xffffffff) throw new RangeError("df");
    if (t.maxImpact < 1 || t.maxImpact > 255) throw new RangeError("maxImpact");
    w.u32(t.df);
    w.u8(t.maxImpact);
    w.u32(headOff);
    w.u32(t.head.length);
    if (t.tail === undefined) {
      w.u16(NO_TAIL);
      w.u32(0);
      w.u32(0);
      w.u8(0);
    } else {
      if (t.tail.file < 0 || t.tail.file >= NO_TAIL) throw new RangeError("tail file");
      w.u16(t.tail.file);
      w.u32(t.tail.off);
      w.u32(t.tail.len);
      w.u8(t.tail.maxImpact);
    }
    headOff += t.head.length;
  }
  for (const t of sorted) w.bytes(t.head);
  return writeFile(Kind.lexpack, n, w.finish());
}

export class PackReader {
  readonly nTerms: number;
  private readonly p: Uint8Array;

  constructor(file: Uint8Array, opts: ReadOptions = {}) {
    const { header, payload } = openFile(file, Kind.lexpack, opts);
    this.p = payload;
    this.nTerms = this.u32(0);
    check(this.nTerms === header.itemCount, "n_terms != item_count");
    check(4 + (8 + PACK_ENTRY_BYTES) * this.nTerms <= payload.length, "pack tables run past end");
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

  /** Index of `hash` in the term table, or -1. Binary search on (hi, lo) without BigInt. */
  indexOf(hash: bigint): number {
    const qlo = Number(hash & 0xffffffffn);
    const qhi = Number((hash >> 32n) & 0xffffffffn);
    let lo = 0;
    let hi = this.nTerms - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const at = 4 + 8 * mid;
      const mhi = this.u32(at + 4);
      const mlo = this.u32(at);
      if (mhi < qhi || (mhi === qhi && mlo < qlo)) lo = mid + 1;
      else if (mhi > qhi || mlo > qlo) hi = mid - 1;
      else return mid;
    }
    return -1;
  }

  entry(index: number): TermEntry {
    check(Number.isInteger(index) && index >= 0 && index < this.nTerms, "term index");
    const at = 4 + 8 * this.nTerms + PACK_ENTRY_BYTES * index;
    const p = this.p;
    const e: TermEntry = {
      df: this.u32(at),
      maxImpact: p[at + 4] as number,
      headOff: this.u32(at + 5),
      headLen: this.u32(at + 9),
      tailFile: (p[at + 13] as number) | ((p[at + 14] as number) << 8),
      tailOff: this.u32(at + 15),
      tailLen: this.u32(at + 19),
      tailMaxImpact: p[at + 23] as number,
    };
    check(e.headOff + e.headLen <= p.length, "head runs past end");
    return e;
  }

  /** Entry for a term hash, or null when the term is not in the index. */
  find(hash: bigint): TermEntry | null {
    const i = this.indexOf(hash);
    return i < 0 ? null : this.entry(i);
  }

  /** The head posting list of an entry (a view, no copy). */
  head(e: TermEntry): Uint8Array {
    return this.p.subarray(e.headOff, e.headOff + e.headLen);
  }
}

// ---- tails (kind 16) ----------------------------------------------------------------------

/** Builder: packs several terms' tails into one `lex/t{file}.bin` (~128 KB). */
export class TailFileWriter {
  private readonly parts: Uint8Array[] = [];
  private size = 0;

  get bytes(): number {
    return this.size;
  }

  get count(): number {
    return this.parts.length;
  }

  add(list: Uint8Array): { off: number; len: number } {
    const off = this.size;
    this.parts.push(list);
    this.size += list.length;
    return { off, len: list.length };
  }

  finish(): Uint8Array {
    const w = new ByteWriter(this.size);
    for (const p of this.parts) w.bytes(p);
    return writeFile(Kind.lextail, this.parts.length, w.finish());
  }
}

export class TailFileReader {
  private readonly p: Uint8Array;

  constructor(file: Uint8Array, opts: ReadOptions = {}) {
    this.p = openFile(file, Kind.lextail, opts).payload;
  }

  /** The tail posting list at (off, len) from a pack entry. */
  list(off: number, len: number): Uint8Array {
    check(
      Number.isInteger(off) && Number.isInteger(len) && off + len <= this.p.length,
      "tail range",
    );
    return this.p.subarray(off, off + len);
  }
}
