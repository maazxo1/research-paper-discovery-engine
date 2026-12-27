/**
 * The production `mode=quick` path for one query, as the web app runs it (ADR-031):
 * `retrieve()` with `BROWSER_BUDGET`, then weighted RRF. The same function and budget the
 * browser uses, so the evaluated rows are the served ones. Filters, the D1 delta segment and
 * navigational pins are left out: the LitSearch queries use none of them.
 */
import type { AssetSource, HotSet, IndexHandle } from "@rpde/index-access";
import type { Plan } from "@rpde/query-parser";
import type { RankedList } from "@rpde/ranking";
import {
  type AccumulatorPool,
  BROWSER_BUDGET,
  type DenseResult,
  diversify,
  fuse,
  type LexicalResult,
  type PoolEntry,
  type RetrievalBudget,
  retrieve,
} from "@rpde/search";

export interface QuickRun {
  readonly lex: LexicalResult | null;
  readonly dense: DenseResult | null;
  /** RRF + cluster diversification (row C; removed from the served path by ADR-029). */
  readonly fused: readonly PoolEntry[];
  /** RRF only, as served (row C0). */
  readonly fusedNoDiv: readonly PoolEntry[];
  readonly reads: number;
  readonly bytes: number;
  readonly partial: boolean;
  readonly ms: number;
}

export async function quickSearch(
  base: AssetSource,
  handle: IndexHandle,
  hot: HotSet,
  plan: Plan,
  vector: Float32Array | null,
  pool: AccumulatorPool,
  budget: RetrievalBudget = BROWSER_BUDGET,
): Promise<QuickRun> {
  const t0 = performance.now();
  const accumulator = pool.acquire();
  const r = await retrieve(base, handle, plan, {
    budget,
    vector: Promise.resolve(plan.denseText.length === 0 ? null : vector),
    centroids: async () => hot.centroids,
    accumulator,
  }).finally(() => pool.release(accumulator));
  if (r.errors.length > 0) throw r.errors[0]?.error;

  const lists: RankedList[] = [];
  if (r.lex !== null)
    lists.push({ name: "lex", ids: [...r.lex.ids], weight: plan.weights.lexical });
  if (r.dense !== null) {
    lists.push({ name: "dense", ids: [...r.dense.ids], weight: plan.weights.dense });
  }
  const fusedNoDiv = fuse(lists, []);
  const fused = diversify([...fusedNoDiv], hot.centroids.firstDoc);
  return {
    lex: r.lex,
    dense: r.dense,
    fused,
    fusedNoDiv,
    reads: r.reads,
    bytes: r.bytes,
    partial: r.partial,
    ms: performance.now() - t0,
  };
}
