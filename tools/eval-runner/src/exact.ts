/**
 * Exhaustive lexical references (doc 08 §4 rows A–A2 and the tokenizer ablation T0–T3).
 * They score with the builder's own impacts (`computeImpacts`), so each row differs from
 * the next by exactly one engineering step:
 *
 *   A   float BM25F impacts, every posting, no pruning
 *   A1  u8 impacts as stored in the index, every posting
 *   A2  A1 with static pruning (terms with df > threshold keep their top postings)
 *   A3  the production engine over the built files (not here: @rpde/search)
 */
import type { ImpactTable, LexicalParams } from "@rpde/index-builder/lexical";
import type { LexTerm } from "@rpde/query-parser";
import { TopK } from "@rpde/ranking";

export type ExactMode = "float" | "u8" | "pruned";

export interface Ranked {
  readonly ids: Uint32Array;
  readonly scores: Float64Array;
}

export class ExactLexical {
  private readonly acc: Float64Array;
  private readonly touched: Uint32Array;
  private readonly prunedMask = new Map<number, Uint8Array>();

  constructor(
    readonly table: ImpactTable,
    private readonly params: Pick<LexicalParams, "pruneThresholdDf" | "pruneKeep">,
  ) {
    this.acc = new Float64Array(table.nDocs);
    this.touched = new Uint32Array(table.nDocs);
  }

  /**
   * Which postings of term `t` survive static pruning: the builder keeps the top `pruneKeep`
   * by quantised impact, ties broken by ascending doc id (tools/index-builder lexical.ts).
   */
  private survivors(t: number): Uint8Array | null {
    const { offsets, quantized, docs } = this.table;
    const s = offsets[t] as number;
    const e = offsets[t + 1] as number;
    if (e - s <= this.params.pruneThresholdDf) return null;
    let mask = this.prunedMask.get(t);
    if (mask === undefined) {
      const idx = Array.from({ length: e - s }, (_, i) => s + i);
      idx.sort(
        (a, b) =>
          (quantized[b] as number) - (quantized[a] as number) ||
          (docs[a] as number) - (docs[b] as number),
      );
      mask = new Uint8Array(e - s);
      for (const i of idx.slice(0, this.params.pruneKeep)) mask[i - s] = 1;
      this.prunedMask.set(t, mask);
    }
    return mask;
  }

  search(terms: readonly LexTerm[], mode: ExactMode, k: number): Ranked {
    const { offsets, docs, impact, quantized, inTitle, termId } = this.table;
    let n = 0;
    for (const lt of terms) {
      const t = termId.get(lt.term);
      if (t === undefined) continue;
      const s = offsets[t] as number;
      const e = offsets[t + 1] as number;
      const mask = mode === "pruned" ? this.survivors(t) : null;
      for (let i = s; i < e; i++) {
        if (mask !== null && mask[i - s] === 0) continue;
        if (lt.titleOnly && inTitle[i] === 0) continue;
        const d = docs[i] as number;
        if (this.acc[d] === 0) this.touched[n++] = d;
        this.acc[d] =
          (this.acc[d] as number) +
          (mode === "float" ? (impact[i] as number) : (quantized[i] as number));
      }
    }
    // Ascending doc order: a full TopK keeps the first of equal scores, so the lower id wins
    // ties at the cut, as in the engines. (u8 sums tie often.)
    this.touched.subarray(0, n).sort();
    const top = new TopK(k);
    for (let j = 0; j < n; j++) {
      const d = this.touched[j] as number;
      top.push(d, this.acc[d] as number);
      this.acc[d] = 0;
    }
    return sortRanked(top.sorted());
  }
}

/** Best first, equal scores by ascending doc id (the engines' tie rule). */
export function sortRanked(r: { ids: ArrayLike<number>; scores: ArrayLike<number> }): Ranked {
  const order = Array.from({ length: r.ids.length }, (_, i) => i).sort(
    (a, b) =>
      (r.scores[b] as number) - (r.scores[a] as number) ||
      (r.ids[a] as number) - (r.ids[b] as number),
  );
  return {
    ids: Uint32Array.from(order, (i) => r.ids[i] as number),
    scores: Float64Array.from(order, (i) => r.scores[i] as number),
  };
}
