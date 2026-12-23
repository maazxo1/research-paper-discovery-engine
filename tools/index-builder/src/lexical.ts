/**
 * Lexical index build (doc 04 §7): BM25F impacts → u8 quantisation → impact-ordered
 * postings → head/tail split → hashed packs + tail files.
 *
 * Memory: postings live in typed arrays (one entry per (doc, term) pair), not objects, so
 * the 100k sample (~30M entries) fits comfortably. The 1M build partitions terms by pack
 * range and runs passes 3–5 once per partition (Phase 3).
 */
import { termHash } from "@rpde/codecs";
import {
  type PackTerm,
  type Posting,
  splitPostings,
  TailFileWriter,
  writePack,
} from "@rpde/index-format";
import { analyze, authorTerm, type Token, venueTerms } from "@rpde/tokenizer";

export interface LexDoc {
  readonly title: string;
  readonly abstract: string;
  readonly authors: readonly string[];
  readonly venue: string;
}

export interface LexicalParams {
  readonly k1: number;
  readonly b: number;
  readonly wTitle: number;
  readonly wAbstract: number;
  readonly headCapBytes: number;
  readonly pruneThresholdDf: number;
  readonly pruneKeep: number;
  readonly bigramMinDf: number;
  /** The builder picks n_packs so the 99th-percentile pack payload is at most this. */
  readonly packP99Bytes: number;
  readonly tailFileBytes: number;
}

export const DEFAULT_LEXICAL: LexicalParams = {
  k1: 1.2,
  b: 0.75,
  wTitle: 3,
  wAbstract: 1,
  headCapBytes: 8192,
  pruneThresholdDf: 20_000,
  pruneKeep: 20_000,
  bigramMinDf: 10,
  packP99Bytes: 96 * 1024,
  tailFileBytes: 128 * 1024,
};

export interface LexicalStats {
  readonly nTerms: number;
  readonly nTermsDroppedBigrams: number;
  readonly nPostings: number;
  readonly nPruned: number;
  readonly avgdlTitle: number;
  readonly avgdlAbstract: number;
  readonly impactScale: number;
  readonly nPacks: number;
  readonly nTailFiles: number;
  readonly packBytes: { readonly p50: number; readonly p99: number; readonly max: number };
}

export interface LexicalOutput {
  readonly packs: readonly Uint8Array[];
  readonly tails: readonly Uint8Array[];
  readonly stats: LexicalStats;
}

/** Growable typed vector. */
class Vec {
  data: Uint32Array;
  length = 0;
  constructor(cap = 1024) {
    this.data = new Uint32Array(cap);
  }
  push(v: number): void {
    if (this.length === this.data.length) {
      const next = new Uint32Array(this.data.length * 2);
      next.set(this.data);
      this.data = next;
    }
    this.data[this.length++] = v;
  }
  view(): Uint32Array {
    return this.data.subarray(0, this.length);
  }
}

const META = 0xffff; // marker in the title-tf slot: fielded term (a:/v:), tf~ = 1

/**
 * Passes 1–3 of the lexical build: analysis, BM25F impacts (doc 04 §7.2) and u8
 * quantisation, as postings per term in CSR form (ascending doc order). Exported so the
 * evaluation's exact references (doc 08 §4 rows A–A2) score with this very formula.
 */
export interface ImpactTable {
  readonly nDocs: number;
  /** Term strings by term id; ids of dropped bigrams have empty posting ranges. */
  readonly terms: readonly string[];
  readonly termId: ReadonlyMap<string, number>;
  readonly df: Uint32Array;
  /** Postings of term t are [offsets[t], offsets[t + 1]). */
  readonly offsets: Uint32Array;
  readonly docs: Uint32Array;
  /** Float BM25F impact, before quantisation. */
  readonly impact: Float32Array;
  /** u8 impact as stored in the index. */
  readonly quantized: Uint8Array;
  readonly inTitle: Uint8Array;
  readonly impactScale: number;
  readonly avgdlTitle: number;
  readonly avgdlAbstract: number;
  readonly nTermsDroppedBigrams: number;
}

export type Analyzer = (text: string) => readonly Token[];

export function computeImpacts(
  docs: readonly LexDoc[],
  p: LexicalParams = DEFAULT_LEXICAL,
  analyzer: Analyzer = analyze,
): ImpactTable {
  const n = docs.length;
  // ---- pass 1: analyze, intern terms, count tf per field and df ---------------------------
  const ids = new Map<string, number>();
  const termStr: string[] = [];
  const df = new Vec();
  const eDoc = new Vec(1 << 20);
  const eTerm = new Vec(1 << 20);
  const eTfT = new Vec(1 << 20);
  const eTfA = new Vec(1 << 20);
  const lenT = new Float64Array(n);
  const lenA = new Float64Array(n);
  const intern = (t: string): number => {
    let id = ids.get(t);
    if (id === undefined) {
      id = termStr.length;
      ids.set(t, id);
      termStr.push(t);
      df.push(0);
    }
    return id;
  };

  for (let d = 0; d < n; d++) {
    const doc = docs[d] as LexDoc;
    const tfT = new Map<number, number>();
    const tfA = new Map<number, number>();
    for (const tok of analyzer(doc.title)) {
      const id = intern(tok.term);
      tfT.set(id, (tfT.get(id) ?? 0) + 1);
      if (tok.kind === "word" || tok.kind === "compound") lenT[d] = (lenT[d] as number) + 1;
    }
    for (const tok of analyzer(doc.abstract)) {
      const id = intern(tok.term);
      tfA.set(id, (tfA.get(id) ?? 0) + 1);
      if (tok.kind === "word" || tok.kind === "compound") lenA[d] = (lenA[d] as number) + 1;
    }
    const meta = new Set<number>();
    for (const a of doc.authors) {
      const t = authorTerm(a);
      if (t !== null) meta.add(intern(t));
    }
    for (const t of venueTerms(doc.venue)) meta.add(intern(t));

    const seen = new Set<number>([...tfT.keys(), ...tfA.keys()]);
    for (const id of [...seen].sort((a, b) => a - b)) {
      eDoc.push(d);
      eTerm.push(id);
      eTfT.push(tfT.get(id) ?? 0);
      eTfA.push(tfA.get(id) ?? 0);
      df.data[id] = (df.data[id] as number) + 1;
    }
    for (const id of [...meta].sort((a, b) => a - b)) {
      if (seen.has(id)) continue; // cannot happen (a:/v: prefixes), kept for safety
      eDoc.push(d);
      eTerm.push(id);
      eTfT.push(META);
      eTfA.push(0);
      df.data[id] = (df.data[id] as number) + 1;
    }
  }

  // ---- pass 2: BM25F impacts (doc 04 §7.2) -------------------------------------------------
  const nTermsAll = termStr.length;
  const keep = new Uint8Array(nTermsAll);
  let droppedBigrams = 0;
  for (let t = 0; t < nTermsAll; t++) {
    const isBigram = (termStr[t] as string).includes(" ");
    if (isBigram && (df.data[t] as number) < p.bigramMinDf) droppedBigrams++;
    else keep[t] = 1;
  }
  const avgT = Math.max(1e-9, lenT.reduce((a, b) => a + b, 0) / Math.max(1, n));
  const avgA = Math.max(1e-9, lenA.reduce((a, b) => a + b, 0) / Math.max(1, n));
  const m = eDoc.length;
  const impact = new Float32Array(m);
  let nKept = 0;
  for (let i = 0; i < m; i++) {
    const t = eTerm.data[i] as number;
    if (keep[t] === 0) continue;
    const d = eDoc.data[i] as number;
    const dft = df.data[t] as number;
    const idf = Math.log(1 + (n - dft + 0.5) / (dft + 0.5));
    const tt = eTfT.data[i] as number;
    let tf: number;
    if (tt === META) tf = 1;
    else {
      const ta = eTfA.data[i] as number;
      tf =
        (p.wTitle * tt) / (1 - p.b + (p.b * (lenT[d] as number)) / avgT) +
        (p.wAbstract * ta) / (1 - p.b + (p.b * (lenA[d] as number)) / avgA);
    }
    impact[i] = (idf * tf * (p.k1 + 1)) / (tf + p.k1);
    nKept++;
  }
  const sorted = new Float32Array(nKept);
  for (let i = 0, j = 0; i < m; i++)
    if (keep[eTerm.data[i] as number] === 1) sorted[j++] = impact[i] as number;
  sorted.sort();
  const p999 =
    sorted.length === 0 ? 1 : (sorted[Math.floor(0.999 * (sorted.length - 1))] as number);
  const impactScale = Math.max(1e-9, p999 / 255);

  // ---- pass 3: postings per term (CSR); entries are already in ascending doc order --------
  const offsets = new Uint32Array(nTermsAll + 1);
  for (let i = 0; i < m; i++) {
    const t = eTerm.data[i] as number;
    if (keep[t] === 1) offsets[t + 1] = (offsets[t + 1] as number) + 1;
  }
  for (let t = 0; t < nTermsAll; t++)
    offsets[t + 1] = (offsets[t + 1] as number) + (offsets[t] as number);
  const fill = offsets.slice(0, nTermsAll);
  const pDoc = new Uint32Array(nKept);
  const pQ = new Uint8Array(nKept);
  const pImpact = new Float32Array(nKept);
  const pTitle = new Uint8Array(nKept);
  for (let i = 0; i < m; i++) {
    const t = eTerm.data[i] as number;
    if (keep[t] === 0) continue;
    const at = fill[t] as number;
    fill[t] = at + 1;
    pDoc[at] = eDoc.data[i] as number;
    pQ[at] = Math.min(255, Math.max(1, Math.round((impact[i] as number) / impactScale)));
    pImpact[at] = impact[i] as number;
    const tt = eTfT.data[i] as number;
    pTitle[at] = tt !== META && tt > 0 ? 1 : 0;
  }

  return {
    nDocs: n,
    terms: termStr,
    termId: ids,
    df: df.view().slice(),
    offsets,
    docs: pDoc,
    impact: pImpact,
    quantized: pQ,
    inTitle: pTitle,
    impactScale,
    avgdlTitle: avgT,
    avgdlAbstract: avgA,
    nTermsDroppedBigrams: droppedBigrams,
  };
}

export function buildLexical(
  docs: readonly LexDoc[],
  p: LexicalParams = DEFAULT_LEXICAL,
): LexicalOutput {
  const tab = computeImpacts(docs, p);
  const { offsets, docs: pDoc, quantized: pQ, inTitle: pTitle, impactScale } = tab;
  const termStr = tab.terms;
  const nTermsAll = termStr.length;
  const nKept = pDoc.length;

  // ---- pass 4: prune, split into head/tail, hash ------------------------------------------
  interface TermOut {
    hash: bigint;
    df: number;
    maxImpact: number;
    head: Uint8Array;
    tail: Uint8Array | null;
    tailMaxImpact: number;
  }
  const outTerms: TermOut[] = [];
  let pruned = 0;
  for (let t = 0; t < nTermsAll; t++) {
    const s = offsets[t] as number;
    const e = offsets[t + 1] as number;
    if (e === s) continue; // a bigram below bigramMinDf (kept terms have df ≥ 1)
    let postings: Posting[] = [];
    for (let k = s; k < e; k++) {
      postings.push({ doc: pDoc[k] as number, impact: pQ[k] as number, title: pTitle[k] === 1 });
    }
    if (postings.length > p.pruneThresholdDf) {
      postings.sort((a, b) => b.impact - a.impact || a.doc - b.doc);
      pruned += postings.length - p.pruneKeep;
      postings = postings.slice(0, p.pruneKeep);
    }
    const split = splitPostings(postings, p.headCapBytes);
    outTerms.push({
      hash: termHash(termStr[t] as string),
      df: tab.df[t] as number,
      maxImpact: split.maxImpact,
      head: split.head,
      tail: split.tail,
      tailMaxImpact: split.tailMaxImpact,
    });
  }

  // ---- pass 5: choose n_packs, assign, write tails then packs -----------------------------
  const entryBytes = outTerms.map((t) => 8 + 24 + t.head.length);
  const totalBytes = entryBytes.reduce((a, b) => a + b, 0);
  let nPacks = Math.max(1, Math.ceil(totalBytes / (p.packP99Bytes * 0.6)));
  let packOf: Uint32Array;
  let sizes: Float64Array;
  for (;;) {
    packOf = new Uint32Array(outTerms.length);
    sizes = new Float64Array(nPacks);
    const big = BigInt(nPacks);
    for (let i = 0; i < outTerms.length; i++) {
      const pk = Number((outTerms[i] as TermOut).hash % big);
      packOf[i] = pk;
      sizes[pk] = (sizes[pk] as number) + (entryBytes[i] as number);
    }
    const sortedSizes = Float64Array.from(sizes).sort();
    const p99 = sortedSizes[Math.floor(0.99 * (sortedSizes.length - 1))] as number;
    if (p99 <= p.packP99Bytes || nPacks > outTerms.length) break;
    nPacks = Math.ceil(nPacks * 1.1);
  }
  const byPack: number[][] = Array.from({ length: nPacks }, () => []);
  for (let i = 0; i < outTerms.length; i++) (byPack[packOf[i] as number] as number[]).push(i);
  for (const list of byPack) {
    list.sort((a, b) => {
      const ha = (outTerms[a] as TermOut).hash;
      const hb = (outTerms[b] as TermOut).hash;
      return ha < hb ? -1 : ha > hb ? 1 : 0;
    });
  }

  const tails: Uint8Array[] = [];
  let writer = new TailFileWriter();
  const tailRef = new Map<number, { file: number; off: number; len: number }>();
  for (const list of byPack) {
    for (const i of list) {
      const tail = (outTerms[i] as TermOut).tail;
      if (tail === null) continue;
      if (writer.count > 0 && writer.bytes + tail.length > p.tailFileBytes) {
        tails.push(writer.finish());
        writer = new TailFileWriter();
      }
      tailRef.set(i, { file: tails.length, ...writer.add(tail) });
    }
  }
  if (writer.count > 0) tails.push(writer.finish());

  const packs = byPack.map((list) =>
    writePack(
      list.map((i): PackTerm => {
        const t = outTerms[i] as TermOut;
        const ref = tailRef.get(i);
        return {
          hash: t.hash,
          df: t.df,
          maxImpact: t.maxImpact,
          head: t.head,
          ...(ref === undefined ? {} : { tail: { ...ref, maxImpact: t.tailMaxImpact } }),
        };
      }),
    ),
  );
  const packSizes = packs.map((b) => b.length).sort((a, b) => a - b);
  const pct = (q: number): number => packSizes[Math.floor(q * (packSizes.length - 1))] ?? 0;
  return {
    packs,
    tails,
    stats: {
      nTerms: outTerms.length,
      nTermsDroppedBigrams: tab.nTermsDroppedBigrams,
      nPostings: nKept,
      nPruned: pruned,
      avgdlTitle: tab.avgdlTitle,
      avgdlAbstract: tab.avgdlAbstract,
      impactScale,
      nPacks,
      nTailFiles: tails.length,
      packBytes: { p50: pct(0.5), p99: pct(0.99), max: pct(1) },
    },
  };
}
