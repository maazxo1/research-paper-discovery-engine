/**
 * Row F, citation expansion (doc 06 §8, plan step 3.11), measured offline only. Expanded
 * papers go straight after the seeds, so the first page is row E's and the row answers one
 * question: do citations reach relevant papers that the text engines missed or ranked low?
 */
import { MAX_SEEDS } from "@rpde/search";
import { type Dist, dist } from "./json-stream.js";

/** `ids` with `added` moved to (or inserted at) the place right after the first `seeds`. */
export function withExpansion(
  ids: readonly number[],
  added: readonly number[],
  seeds = MAX_SEEDS,
): number[] {
  return [...new Set([...ids.slice(0, seeds), ...added, ...ids.slice(seeds)])];
}

export class ExpansionStats {
  private readonly counts: number[] = [];
  private missed = 0;
  private reached = 0;
  private reachedNew = 0;

  constructor(private readonly seeds = MAX_SEEDS) {}

  /** One query: the ranked candidates, the expanded papers and the gold papers. */
  add(ids: readonly number[], added: readonly number[], gold: readonly number[]): void {
    const top = new Set(ids.slice(0, this.seeds));
    const pool = new Set(ids);
    const found = new Set(added);
    this.counts.push(added.length);
    for (const g of gold) {
      if (top.has(g)) continue;
      this.missed++;
      if (!found.has(g)) continue;
      this.reached++;
      if (!pool.has(g)) this.reachedNew++;
    }
  }

  summary(): {
    seeds: number;
    added: Dist;
    gold_missed: number;
    gold_reached: number;
    gold_reached_new: number;
  } {
    return {
      seeds: this.seeds,
      added: dist(this.counts),
      gold_missed: this.missed,
      gold_reached: this.reached,
      gold_reached_new: this.reachedNew,
    };
  }
}
