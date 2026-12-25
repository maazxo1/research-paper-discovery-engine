/**
 * Read-back gates (doc 05 §7.7): a spread sample of the documents is looked up in the written
 * files through the production readers. Doc records must decode to exactly the source rows,
 * and every title term must lead back to its paper with the title bit set.
 */
import { isDeepStrictEqual } from "node:util";
import { termHash } from "@rpde/codecs";
import {
  BLOCK_DOCS,
  DocBlockReader,
  decodePostingList,
  NO_TAIL,
  PackReader,
  paths,
  TailFileReader,
} from "@rpde/index-format";
import { documentTerms, isBigram, type LexicalParams } from "./lexical.js";
import type { SampleDoc } from "./load.js";
import type { FileSink } from "./sink.js";
import { toDocRecord } from "./stores.js";

export const ROUND_TRIP_DOCS = 10_000;
export const GOLDEN_QUERY_DOCS = 200;
const MAX_REPORTED = 5;

export class ReadBack {
  private readonly stride: number;
  private readonly sample: SampleDoc[] = [];

  /** Doc ids follow topic clusters, so an even stride covers every part of the corpus. */
  constructor(nDocs: number) {
    this.stride = Math.max(1, Math.ceil(nDocs / ROUND_TRIP_DOCS));
  }

  add(d: SampleDoc): void {
    if (d.docId % this.stride === 0) this.sample.push(d);
  }

  /** Failures, at most a few per gate: one broken writer would otherwise report thousands. */
  check(v: number, nPacks: number, p: LexicalParams, sink: FileSink): string[] {
    return [
      ...this.docRecords(v, sink).slice(0, MAX_REPORTED),
      ...this.titleTerms(v, nPacks, p, sink).slice(0, MAX_REPORTED),
    ];
  }

  private docRecords(v: number, sink: FileSink): string[] {
    const fail: string[] = [];
    let block = -1;
    let reader: DocBlockReader | null = null;
    for (const d of this.sample) {
      const b = Math.floor(d.docId / BLOCK_DOCS);
      if (reader === null || b !== block) {
        reader = new DocBlockReader(sink.read(paths.doc(v, b)), { verify: true });
        block = b;
      }
      if (!isDeepStrictEqual(reader.doc(d.docId % BLOCK_DOCS), toDocRecord(d))) {
        fail.push(`doc ${d.docId} does not decode to its source row`);
      }
    }
    return fail;
  }

  private titleTerms(v: number, nPacks: number, p: LexicalParams, sink: FileSink): string[] {
    const fail: string[] = [];
    const every = Math.max(1, Math.ceil(this.sample.length / GOLDEN_QUERY_DOCS));
    for (const d of this.sample.filter((_, i) => i % every === 0)) {
      for (const [term, count] of documentTerms(d).counts) {
        if (count.title === 0) continue;
        const hash = termHash(term);
        const pack = new PackReader(sink.read(paths.pack(v, Number(hash % BigInt(nPacks)))));
        const entry = pack.find(hash);
        if (entry === null) {
          // Only a rare bigram may be missing.
          if (!isBigram(term)) fail.push(`title term "${term}" of doc ${d.docId} is not indexed`);
          continue;
        }
        if (entry.df > p.pruneThresholdDf) continue; // its posting may be pruned
        const lists = [pack.head(entry)];
        if (entry.tailFile !== NO_TAIL) {
          const tails = new TailFileReader(sink.read(paths.tail(v, entry.tailFile)));
          lists.push(tails.list(entry.tailOff, entry.tailLen));
        }
        const found = lists.flatMap(decodePostingList).some((s) => {
          const i = Array.from(s.docIds).indexOf(d.docId);
          return i >= 0 && Boolean(s.title[i]);
        });
        if (!found)
          fail.push(`"${term}" does not lead to doc ${d.docId}, which has it in its title`);
      }
    }
    return fail;
  }
}
