/**
 * Lexical index writer (doc 04 §7) with bounded memory: blocked sort-based indexing
 * (Manning, Raghavan & Schütze, *Introduction to Information Retrieval*, ch. 4), with the
 * blocks cut by term hash instead of by document, so no merge step is needed.
 *
 *   add(doc)   analyse; append one 16-byte entry per (document, term) to the spill partition
 *              of the term's hash. The vocabulary is never held in memory: at 1M papers the
 *              distinct bigrams alone would overflow a JavaScript Map (2^24 entries).
 *   finish()   1. per partition: group entries by term, drop rare bigrams, compute impacts
 *              2. find the exact global quantile that scales impacts to u8
 *              3. per partition: quantise, prune, split into head and tail
 *              4. choose n_packs, then write tail files and packs in (pack, hash) order
 *
 * One partition's postings are in memory at a time; what stays is the encoded index itself
 * plus a few numbers per term and per document. The output is the same, byte for byte, for
 * any partition count (lexical-build.test.ts).
 */
import { termHash } from "@rpde/codecs";
import {
  type PackTerm,
  type Posting,
  splitPostings,
  TailFileWriter,
  writePack,
} from "@rpde/index-format";
import {
  averageLength,
  bm25fImpact,
  documentTerms,
  fieldedImpact,
  idfOf,
  isBigram,
  type LexDoc,
  type LexicalParams,
  type LexicalStats,
  lengthNorm,
  quantize,
  SCALE_QUANTILE,
  scaleOf,
} from "./lexical.js";
import type { Spill } from "./spill.js";
import { U32Vec } from "./vec.js";

export interface LexicalSink {
  tail(index: number, bytes: Uint8Array): void;
  pack(index: number, bytes: Uint8Array): void;
}

export interface LexicalBuildOptions {
  /** Power of two. 64 keeps a partition of the 1M corpus near 50 MB. */
  readonly partitions?: number;
  /** Bytes buffered per partition before they go to the spill. */
  readonly bufferBytes?: number;
}

// Entry layout, 4 × u32: hash low, hash high, document, counts. Counts pack the title tf
// (high 16 bits; FIELDED marks author/venue terms), the bigram flag and the abstract tf.
const ENTRY_WORDS = 4;
const FIELDED = 0xffff;
const BIGRAM_BIT = 0x8000;
const MAX_TF_TITLE = FIELDED - 1;
const MAX_TF_ABSTRACT = BIGRAM_BIT - 1;

/** Distinct terms whose hash is remembered; frequent words repeat in almost every document. */
const HASH_CACHE_TERMS = 1 << 19;

const bytesOf = (a: Uint32Array | Float32Array | Uint8Array): Uint8Array =>
  new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

/** Encoded terms of the whole index: numbers in typed vectors, bytes in one arena per partition. */
class EncodedTerms {
  readonly lo = new U32Vec();
  readonly hi = new U32Vec();
  readonly df = new U32Vec();
  /** maxImpact | tailMaxImpact << 8. */
  readonly impacts = new U32Vec();
  readonly partition = new U32Vec();
  readonly off = new U32Vec();
  readonly headLen = new U32Vec();
  readonly tailLen = new U32Vec();
  readonly arenas: Uint8Array[] = [];

  get length(): number {
    return this.lo.length;
  }

  hash(i: number): bigint {
    return (BigInt(this.hi.get(i)) << 32n) | BigInt(this.lo.get(i));
  }

  head(i: number): Uint8Array {
    const o = this.off.get(i);
    return (this.arenas[this.partition.get(i)] as Uint8Array).subarray(o, o + this.headLen.get(i));
  }

  tail(i: number): Uint8Array {
    const o = this.off.get(i) + this.headLen.get(i);
    return (this.arenas[this.partition.get(i)] as Uint8Array).subarray(o, o + this.tailLen.get(i));
  }
}

/** One partition grouped by term: postings of term t are [offsets[t], offsets[t + 1]). */
interface Grouped {
  readonly lo: Uint32Array;
  readonly hi: Uint32Array;
  readonly offsets: Uint32Array;
  readonly docs: Uint32Array;
  readonly impact: Float32Array;
  readonly inTitle: Uint8Array;
}

export class LexicalBuilder {
  private readonly partitions: number;
  private readonly shift: number;
  private readonly bufWords: number;
  private readonly bufs: Uint32Array[];
  private readonly fill: Uint32Array;
  private readonly lenTitle = new U32Vec();
  private readonly lenAbstract = new U32Vec();
  private readonly hashCache = new Map<string, bigint>();
  private finished = false;

  constructor(
    private readonly p: LexicalParams,
    private readonly spill: Spill,
    o: LexicalBuildOptions = {},
  ) {
    const parts = o.partitions ?? 64;
    if (!Number.isInteger(parts) || parts < 1 || parts > 4096 || (parts & (parts - 1)) !== 0) {
      throw new RangeError(`partitions must be a power of two up to 4096, got ${parts}`);
    }
    this.partitions = parts;
    this.shift = 32 - Math.log2(parts);
    this.bufWords =
      ENTRY_WORDS * Math.max(1, Math.floor((o.bufferBytes ?? 256 * 1024) / (4 * ENTRY_WORDS)));
    this.bufs = Array.from({ length: parts }, () => new Uint32Array(this.bufWords));
    this.fill = new Uint32Array(parts);
  }

  /** Adds the next document; ids are assigned in call order from 0. */
  add(doc: LexDoc): void {
    if (this.finished) throw new Error("lexical builder is finished");
    const d = this.lenTitle.length;
    const { counts, lenTitle, lenAbstract } = documentTerms(doc);
    this.lenTitle.push(lenTitle);
    this.lenAbstract.push(lenAbstract);
    for (const [term, c] of counts) {
      if (c.title > MAX_TF_TITLE || c.abstract > MAX_TF_ABSTRACT) {
        throw new RangeError(`document ${d}: "${term}" occurs too often to store its count`);
      }
      const tfTitle = c.fielded ? FIELDED : c.title;
      this.push(
        this.hash(term),
        d,
        (tfTitle << 16) | (isBigram(term) ? BIGRAM_BIT : 0) | c.abstract,
      );
    }
  }

  private hash(term: string): bigint {
    let h = this.hashCache.get(term);
    if (h === undefined) {
      h = termHash(term);
      if (this.hashCache.size >= HASH_CACHE_TERMS) this.hashCache.clear();
      this.hashCache.set(term, h);
    }
    return h;
  }

  private push(hash: bigint, doc: number, counts: number): void {
    const hi = Number(hash >> 32n);
    // `>>> 32` is `>>> 0` in JavaScript, so one partition needs its own case.
    const part = this.partitions === 1 ? 0 : hi >>> this.shift;
    const buf = this.bufs[part] as Uint32Array;
    let at = this.fill[part] as number;
    if (at === this.bufWords) {
      this.spill.append(`p${part}`, bytesOf(buf));
      at = 0;
    }
    buf[at] = Number(hash & 0xffffffffn);
    buf[at + 1] = hi;
    buf[at + 2] = doc;
    buf[at + 3] = counts;
    this.fill[part] = at + ENTRY_WORDS;
  }

  finish(sink: LexicalSink): LexicalStats {
    if (this.finished) throw new Error("lexical builder is finished");
    this.finished = true;
    for (let part = 0; part < this.partitions; part++) {
      const words = this.fill[part] as number;
      if (words > 0) {
        this.spill.append(`p${part}`, bytesOf((this.bufs[part] as Uint32Array).subarray(0, words)));
      }
    }
    this.bufs.length = 0;
    this.hashCache.clear();

    const nDocs = this.lenTitle.length;
    const sum = (v: Uint32Array): number => v.reduce((a, b) => a + b, 0);
    const avgT = averageLength(sum(this.lenTitle.view()), nDocs);
    const avgA = averageLength(sum(this.lenAbstract.view()), nDocs);

    const quantile = new FloatQuantile();
    let dropped = 0;
    for (let part = 0; part < this.partitions; part++) {
      dropped += this.group(part, nDocs, avgT, avgA, quantile);
    }
    const nPostings = quantile.count;
    const impactScale = scaleOf(
      nPostings === 0
        ? 1
        : quantile.at(Math.floor(SCALE_QUANTILE * (nPostings - 1)), this.impactBlocks()),
    );

    const terms = new EncodedTerms();
    let pruned = 0;
    for (let part = 0; part < this.partitions; part++) {
      pruned += this.encode(part, impactScale, terms);
    }

    const { nPacks, nTailFiles, packSizes } = writePacks(terms, this.p, sink);
    packSizes.sort((a, b) => a - b);
    const pct = (q: number): number => packSizes[Math.floor(q * (packSizes.length - 1))] ?? 0;
    return {
      nTerms: terms.length,
      nTermsDroppedBigrams: dropped,
      nPostings,
      nPruned: pruned,
      avgdlTitle: avgT,
      avgdlAbstract: avgA,
      impactScale,
      nPacks,
      nTailFiles,
      packBytes: { p50: pct(0.5), p99: pct(0.99), max: pct(1) },
    };
  }

  /** Step 1: entries of one partition → postings per term with float impacts, spilled again. */
  private group(
    part: number,
    nDocs: number,
    avgT: number,
    avgA: number,
    quantile: FloatQuantile,
  ): number {
    const { p } = this;
    const raw = this.spill.read(`p${part}`);
    this.spill.drop(`p${part}`);
    const e = new Uint32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
    const m = e.length / ENTRY_WORDS;

    // Term ids by open addressing on the 64-bit hash (≤ 50% full).
    const capacity = 2 ** Math.ceil(Math.log2(Math.max(2, 2 * m)));
    const slots = new Uint32Array(capacity); // term id + 1; 0 = free
    const lo = new U32Vec();
    const hi = new U32Vec();
    const df = new U32Vec();
    const last = new U32Vec();
    const bigram = new U32Vec();
    const termOf = new Uint32Array(m);
    for (let i = 0; i < m; i++) {
      const at = i * ENTRY_WORDS;
      const l = e[at] as number;
      const h = e[at + 1] as number;
      const doc = e[at + 2] as number;
      const isBi = ((e[at + 3] as number) & BIGRAM_BIT) !== 0 ? 1 : 0;
      let s = l & (capacity - 1);
      let t = -1;
      for (;;) {
        t = (slots[s] as number) - 1;
        if (t < 0 || (lo.get(t) === l && hi.get(t) === h)) break;
        s = (s + 1) & (capacity - 1);
      }
      if (t < 0) {
        t = lo.length;
        slots[s] = t + 1;
        lo.push(l);
        hi.push(h);
        df.push(1);
        last.push(doc);
        bigram.push(isBi);
      } else {
        // A document lists each term once, so a repeat means two terms share a hash.
        if (last.get(t) === doc || bigram.get(t) !== isBi) {
          throw new RangeError(`term hash collision ${hex64(h, l)} in document ${doc}`);
        }
        df.add(t, 1);
        last.add(t, doc - last.get(t));
      }
      termOf[i] = t;
    }

    // Kept terms, renumbered; their postings in CSR form. Entries are in document order.
    const nAll = lo.length;
    const newId = new Uint32Array(nAll); // kept id + 1; 0 = dropped
    const kLo = new U32Vec();
    const kHi = new U32Vec();
    const offs = new U32Vec();
    offs.push(0);
    for (let t = 0; t < nAll; t++) {
      if (bigram.get(t) === 1 && df.get(t) < p.bigramMinDf) continue;
      kLo.push(lo.get(t));
      kHi.push(hi.get(t));
      newId[t] = kLo.length;
      offs.push(offs.get(offs.length - 1) + df.get(t));
    }
    const nKept = offs.get(offs.length - 1);
    const next = offs.view().slice();
    const docs = new Uint32Array(nKept);
    const impact = new Float32Array(nKept);
    const inTitle = new Uint8Array(nKept);
    const idf = new Float64Array(nAll);
    for (let t = 0; t < nAll; t++) idf[t] = idfOf(nDocs, df.get(t));
    for (let i = 0; i < m; i++) {
      const t = termOf[i] as number;
      const id = (newId[t] as number) - 1;
      if (id < 0) continue;
      const doc = e[i * ENTRY_WORDS + 2] as number;
      const counts = e[i * ENTRY_WORDS + 3] as number;
      const tfTitle = counts >>> 16;
      const at = next[id] as number;
      next[id] = at + 1;
      docs[at] = doc;
      impact[at] =
        tfTitle === FIELDED
          ? fieldedImpact(p, idf[t] as number)
          : bm25fImpact(
              p,
              idf[t] as number,
              tfTitle,
              counts & MAX_TF_ABSTRACT,
              lengthNorm(p.b, this.lenTitle.get(doc), avgT),
              lengthNorm(p.b, this.lenAbstract.get(doc), avgA),
            );
      inTitle[at] = tfTitle !== FIELDED && tfTitle > 0 ? 1 : 0;
    }
    quantile.add(impact);
    this.spill.append(`lo${part}`, bytesOf(kLo.view()));
    this.spill.append(`hi${part}`, bytesOf(kHi.view()));
    this.spill.append(`offsets${part}`, bytesOf(offs.view()));
    this.spill.append(`docs${part}`, bytesOf(docs));
    this.spill.append(`impact${part}`, bytesOf(impact));
    this.spill.append(`title${part}`, inTitle);
    return nAll - kLo.length;
  }

  private *impactBlocks(): Generator<Float32Array> {
    for (let part = 0; part < this.partitions; part++) {
      yield new Float32Array(this.spill.read(`impact${part}`).buffer);
    }
  }

  private readGrouped(part: number): Grouped {
    const take = (name: string): ArrayBuffer => {
      const b = this.spill.read(`${name}${part}`);
      this.spill.drop(`${name}${part}`);
      return b.buffer;
    };
    return {
      lo: new Uint32Array(take("lo")),
      hi: new Uint32Array(take("hi")),
      offsets: new Uint32Array(take("offsets")),
      docs: new Uint32Array(take("docs")),
      impact: new Float32Array(take("impact")),
      inTitle: new Uint8Array(take("title")),
    };
  }

  /** Step 3: quantise, prune and split every term of one partition. Returns postings pruned. */
  private encode(part: number, scale: number, terms: EncodedTerms): number {
    const { p } = this;
    const g = this.readGrouped(part);
    const chunks: Uint8Array[] = [];
    let used = 0;
    let pruned = 0;
    for (let t = 0; t < g.lo.length; t++) {
      const from = g.offsets[t] as number;
      const to = g.offsets[t + 1] as number;
      const posting = (k: number): Posting => ({
        doc: g.docs[k] as number,
        impact: quantize(g.impact[k] as number, scale),
        title: g.inTitle[k] === 1,
      });
      let postings: Posting[];
      if (to - from > p.pruneThresholdDf) {
        postings = topPostings(from, to, p.pruneKeep, (k) => posting(k).impact).map(posting);
        pruned += to - from - p.pruneKeep;
      } else {
        postings = Array.from({ length: to - from }, (_, i) => posting(from + i));
      }
      const split = splitPostings(postings, p.headCapBytes);
      terms.lo.push(g.lo[t] as number);
      terms.hi.push(g.hi[t] as number);
      terms.df.push(to - from);
      terms.impacts.push(split.maxImpact | (split.tailMaxImpact << 8));
      terms.partition.push(part);
      terms.off.push(used);
      terms.headLen.push(split.head.length);
      terms.tailLen.push(split.tail?.length ?? 0);
      chunks.push(split.head);
      used += split.head.length;
      if (split.tail !== null) {
        chunks.push(split.tail);
        used += split.tail.length;
      }
    }
    const arena = new Uint8Array(used);
    let at = 0;
    for (const c of chunks) {
      arena.set(c, at);
      at += c.length;
    }
    terms.arenas[part] = arena;
    return pruned;
  }
}

const hex64 = (hi: number, lo: number): string =>
  hi.toString(16).padStart(8, "0") + lo.toString(16).padStart(8, "0");

/** The `keep` best posting positions in [from, to): highest impact first, then lowest document. */
function topPostings(
  from: number,
  to: number,
  keep: number,
  impactOf: (k: number) => number,
): number[] {
  // One sortable number per posting: positions within a term are already in document order.
  const keys = new Float64Array(to - from);
  for (let k = from; k < to; k++) keys[k - from] = (255 - impactOf(k)) * 2 ** 32 + (k - from);
  keys.sort();
  return Array.from(keys.subarray(0, keep), (v) => from + (v % 2 ** 32));
}

/**
 * Step 4. Packs are filled by hash, so the pack count that keeps the 99th-percentile pack
 * within its limit is found by trying: a few passes over one number per term.
 */
function writePacks(
  terms: EncodedTerms,
  p: LexicalParams,
  sink: LexicalSink,
): { nPacks: number; nTailFiles: number; packSizes: number[] } {
  const n = terms.length;
  const entryBytes = (i: number): number => 8 + 24 + terms.headLen.get(i);
  let total = 0;
  for (let i = 0; i < n; i++) total += entryBytes(i);

  const packOf = new Uint32Array(n);
  let nPacks = Math.max(1, Math.ceil(total / (p.packP99Bytes * 0.6)));
  for (;;) {
    const sizes = new Float64Array(nPacks);
    const wrap = 2 ** 32 % nPacks;
    for (let i = 0; i < n; i++) {
      // hash mod nPacks without BigInt; exact while nPacks < 2^26.
      const pk = ((terms.hi.get(i) % nPacks) * wrap + (terms.lo.get(i) % nPacks)) % nPacks;
      packOf[i] = pk;
      sizes[pk] = (sizes[pk] as number) + entryBytes(i);
    }
    sizes.sort();
    if ((sizes[Math.floor(0.99 * (nPacks - 1))] as number) <= p.packP99Bytes || nPacks > n) break;
    nPacks = Math.ceil(nPacks * 1.1);
  }

  // Terms by (pack, hash): counting sort by pack, then each pack by hash.
  const start = new Uint32Array(nPacks + 1);
  for (const pk of packOf) start[pk + 1] = (start[pk + 1] as number) + 1;
  for (let k = 0; k < nPacks; k++) start[k + 1] = (start[k + 1] as number) + (start[k] as number);
  const next = start.slice(0, nPacks);
  const order = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const pk = packOf[i] as number;
    const at = next[pk] as number;
    next[pk] = at + 1;
    order[at] = i;
  }
  for (let k = 0; k < nPacks; k++) {
    order
      .subarray(start[k] as number, start[k + 1] as number)
      .sort((a, b) => terms.hi.get(a) - terms.hi.get(b) || terms.lo.get(a) - terms.lo.get(b));
  }

  const packSizes: number[] = [];
  let writer = new TailFileWriter();
  let nTailFiles = 0;
  const flush = (): void => {
    sink.tail(nTailFiles++, writer.finish());
    writer = new TailFileWriter();
  };
  for (let k = 0; k < nPacks; k++) {
    const pack: PackTerm[] = [];
    for (const i of order.subarray(start[k] as number, start[k + 1] as number)) {
      const impacts = terms.impacts.get(i);
      const term = {
        hash: terms.hash(i),
        df: terms.df.get(i),
        maxImpact: impacts & 0xff,
        head: terms.head(i),
      };
      const tail = terms.tail(i);
      if (tail.length === 0) {
        pack.push(term);
        continue;
      }
      if (writer.count > 0 && writer.bytes + tail.length > p.tailFileBytes) flush();
      pack.push({
        ...term,
        tail: { file: nTailFiles, ...writer.add(tail), maxImpact: impacts >>> 8 },
      });
    }
    const bytes = writePack(pack);
    packSizes.push(bytes.length);
    sink.pack(k, bytes);
  }
  if (writer.count > 0) flush();
  return { nPacks, nTailFiles, packSizes };
}

/**
 * The exact k-th smallest of many positive floats without holding them: the bit patterns of
 * positive float32 numbers sort like the numbers, so one histogram finds the high 16 bits of
 * the answer and a second look at the data finds the low 16.
 */
export class FloatQuantile {
  private readonly high = new Float64Array(1 << 16);
  count = 0;

  add(values: Float32Array): void {
    const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
    for (const b of bits) {
      if (b >= 0x7f800000) throw new RangeError("quantile needs finite, non-negative numbers");
      this.high[b >>> 16] = (this.high[b >>> 16] as number) + 1;
    }
    this.count += values.length;
  }

  /** `blocks` must yield the same values again, in any order. */
  at(rank: number, blocks: Iterable<Float32Array>): number {
    if (!(rank >= 0 && rank < this.count)) throw new RangeError(`rank ${rank} of ${this.count}`);
    let left = rank;
    let bucket = 0;
    while (left >= (this.high[bucket] as number)) left -= this.high[bucket++] as number;
    const low = new Float64Array(1 << 16);
    for (const v of blocks) {
      for (const b of new Uint32Array(v.buffer, v.byteOffset, v.length)) {
        if (b >>> 16 === bucket) low[b & 0xffff] = (low[b & 0xffff] as number) + 1;
      }
    }
    let bits = 0;
    while (left >= (low[bits] as number)) left -= low[bits++] as number;
    return new Float32Array(Uint32Array.of(((bucket << 16) | bits) >>> 0).buffer)[0] as number;
  }
}
