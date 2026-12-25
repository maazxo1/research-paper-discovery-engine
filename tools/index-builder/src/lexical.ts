/**
 * Lexical scoring for the index (doc 04 §7): build parameters, per-document term counts and
 * the BM25F impact formula. `lexical-build.ts` writes the index with them; `computeImpacts`
 * is the exact in-memory table the evaluation uses on the sample (doc 08 §4 rows A–A2).
 */
import { analyze, authorTerm, type Token, venueTerms } from "@rpde/tokenizer";
import { U32Vec } from "./vec.js";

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

export type Analyzer = (text: string) => readonly Token[];

/** How often a term occurs in one document; `fielded` marks author and venue terms (tf~ = 1). */
export interface TermCount {
  title: number;
  abstract: number;
  readonly fielded: boolean;
}

export interface DocTerms {
  readonly counts: ReadonlyMap<string, TermCount>;
  /** Field lengths in words (bigrams and fielded terms do not count). */
  readonly lenTitle: number;
  readonly lenAbstract: number;
}

/** Analyses one document: title and abstract terms, then the author (a:) and venue (v:) terms. */
export function documentTerms(doc: LexDoc, analyzer: Analyzer = analyze): DocTerms {
  const counts = new Map<string, TermCount>();
  let lenTitle = 0;
  let lenAbstract = 0;
  const count = (term: string): TermCount => {
    let c = counts.get(term);
    if (c === undefined) {
      c = { title: 0, abstract: 0, fielded: false };
      counts.set(term, c);
    }
    return c;
  };
  for (const tok of analyzer(doc.title)) {
    count(tok.term).title++;
    if (tok.kind === "word" || tok.kind === "compound") lenTitle++;
  }
  for (const tok of analyzer(doc.abstract)) {
    count(tok.term).abstract++;
    if (tok.kind === "word" || tok.kind === "compound") lenAbstract++;
  }
  const fielded = (term: string): void => {
    // The a:/v: prefixes keep fielded terms apart from text terms; text wins if they ever meet.
    if (!counts.has(term)) counts.set(term, { title: 0, abstract: 0, fielded: true });
  };
  for (const a of doc.authors) {
    const t = authorTerm(a);
    if (t !== null) fielded(t);
  }
  for (const t of venueTerms(doc.venue)) fielded(t);
  return { counts, lenTitle, lenAbstract };
}

/** Bigrams under `bigramMinDf` are left out of the index. */
export const isBigram = (term: string): boolean => term.includes(" ");

/** Mean field length, never 0 (it is a divisor). */
export const averageLength = (total: number, nDocs: number): number =>
  Math.max(1e-9, total / Math.max(1, nDocs));

export const idfOf = (nDocs: number, df: number): number =>
  Math.log(1 + (nDocs - df + 0.5) / (df + 0.5));

/** Title/abstract length normalisation of one document (doc 04 §7.2). */
export const lengthNorm = (b: number, len: number, avg: number): number => 1 - b + (b * len) / avg;

/** BM25F impact of a term in a document (doc 04 §7.2). */
export function bm25fImpact(
  p: LexicalParams,
  idf: number,
  tfTitle: number,
  tfAbstract: number,
  normTitle: number,
  normAbstract: number,
): number {
  return saturate(
    p,
    idf,
    (p.wTitle * tfTitle) / normTitle + (p.wAbstract * tfAbstract) / normAbstract,
  );
}

/** Impact of a fielded (author or venue) term: tf~ = 1, no length normalisation. */
export const fieldedImpact = (p: LexicalParams, idf: number): number => saturate(p, idf, 1);

const saturate = (p: LexicalParams, idf: number, tf: number): number =>
  (idf * tf * (p.k1 + 1)) / (tf + p.k1);

/** The quantile of all impacts that maps to 255. */
export const SCALE_QUANTILE = 0.999;
export const scaleOf = (quantileImpact: number): number => Math.max(1e-9, quantileImpact / 255);
export const quantize = (impact: number, scale: number): number =>
  Math.min(255, Math.max(1, Math.round(impact / scale)));

const META = 0xffffffff; // marker in the title-tf slot: fielded term

/**
 * Analysis, BM25F impacts and u8 quantisation in memory, as postings per term in CSR form
 * (ascending doc order): the evaluation's exact references score with the index's formula.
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

export function computeImpacts(
  docs: readonly LexDoc[],
  p: LexicalParams = DEFAULT_LEXICAL,
  analyzer: Analyzer = analyze,
): ImpactTable {
  const n = docs.length;
  // ---- pass 1: analyze, intern terms, count tf per field and df ---------------------------
  const ids = new Map<string, number>();
  const termStr: string[] = [];
  const df = new U32Vec();
  const eDoc = new U32Vec(1 << 20);
  const eTerm = new U32Vec(1 << 20);
  const eTfT = new U32Vec(1 << 20);
  const eTfA = new U32Vec(1 << 20);
  const lenT = new Float64Array(n);
  const lenA = new Float64Array(n);
  for (let d = 0; d < n; d++) {
    const { counts, lenTitle, lenAbstract } = documentTerms(docs[d] as LexDoc, analyzer);
    lenT[d] = lenTitle;
    lenA[d] = lenAbstract;
    for (const [term, c] of counts) {
      let id = ids.get(term);
      if (id === undefined) {
        id = termStr.length;
        ids.set(term, id);
        termStr.push(term);
        df.push(0);
      }
      eDoc.push(d);
      eTerm.push(id);
      eTfT.push(c.fielded ? META : c.title);
      eTfA.push(c.abstract);
      df.add(id, 1);
    }
  }

  // ---- pass 2: BM25F impacts (doc 04 §7.2) -------------------------------------------------
  const nTermsAll = termStr.length;
  const keep = new Uint8Array(nTermsAll);
  let droppedBigrams = 0;
  for (let t = 0; t < nTermsAll; t++) {
    if (isBigram(termStr[t] as string) && df.get(t) < p.bigramMinDf) droppedBigrams++;
    else keep[t] = 1;
  }
  const sum = (a: Float64Array): number => a.reduce((x, y) => x + y, 0);
  const avgT = averageLength(sum(lenT), n);
  const avgA = averageLength(sum(lenA), n);
  const m = eDoc.length;
  const impact = new Float32Array(m);
  let nKept = 0;
  for (let i = 0; i < m; i++) {
    const t = eTerm.get(i);
    if (keep[t] === 0) continue;
    const d = eDoc.get(i);
    const idf = idfOf(n, df.get(t));
    const tt = eTfT.get(i);
    impact[i] =
      tt === META
        ? fieldedImpact(p, idf)
        : bm25fImpact(
            p,
            idf,
            tt,
            eTfA.get(i),
            lengthNorm(p.b, lenT[d] as number, avgT),
            lengthNorm(p.b, lenA[d] as number, avgA),
          );
    nKept++;
  }
  const sorted = new Float32Array(nKept);
  for (let i = 0, j = 0; i < m; i++)
    if (keep[eTerm.get(i)] === 1) sorted[j++] = impact[i] as number;
  sorted.sort();
  const top =
    sorted.length === 0 ? 1 : (sorted[Math.floor(SCALE_QUANTILE * (sorted.length - 1))] as number);
  const impactScale = scaleOf(top);

  // ---- pass 3: postings per term (CSR); entries are already in ascending doc order --------
  const offsets = new Uint32Array(nTermsAll + 1);
  for (let i = 0; i < m; i++) {
    const t = eTerm.get(i);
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
    const t = eTerm.get(i);
    if (keep[t] === 0) continue;
    const at = fill[t] as number;
    fill[t] = at + 1;
    pDoc[at] = eDoc.get(i);
    pQ[at] = quantize(impact[i] as number, impactScale);
    pImpact[at] = impact[i] as number;
    const tt = eTfT.get(i);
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
