/**
 * Reference lexical build: the original in-memory writer (one object per posting), kept as an
 * oracle. The production `LexicalBuilder` must produce the same bytes (lexical-build.test.ts).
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
  computeImpacts,
  DEFAULT_LEXICAL,
  type LexDoc,
  type LexicalParams,
  type LexicalStats,
} from "../src/lexical.js";

export interface LexicalOutput {
  readonly packs: readonly Uint8Array[];
  readonly tails: readonly Uint8Array[];
  readonly stats: LexicalStats;
}

export function referenceLexical(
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
