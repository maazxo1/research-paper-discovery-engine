/**
 * The production `mode=quick` path for one query, as apps/worker/src/search/route.ts runs it
 * (wave A and the shape step), minus what an offline benchmark has no use for: filters,
 * the D1 delta segment, navigational pins and the HTTP layer. Same engines, same per-search
 * read budget, same RRF weights by query class, same diversification.
 */
import {
  type AssetSource,
  BudgetedSource,
  type HotSet,
  type IndexHandle,
  ReadBudgetError,
  SEARCH_READ_LIMITS,
} from "@rpde/index-access";
import type { Plan } from "@rpde/query-parser";
import type { RankedList } from "@rpde/ranking";
import {
  type DenseResult,
  diversify,
  fuse,
  type LexicalResult,
  type PoolEntry,
  packPaths,
  searchDense,
  searchLexical,
} from "@rpde/search";

/** apps/worker/src/search/route.ts WAVE_A_READS. */
export const WAVE_A_READS = 20;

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
  readonly ms: { readonly lex: number; readonly dense: number; readonly total: number };
}

export async function quickSearch(
  base: AssetSource,
  handle: IndexHandle,
  hot: HotSet,
  plan: Plan,
  vector: Float32Array | null,
): Promise<QuickRun> {
  const t0 = performance.now();
  const source = new BudgetedSource(base, SEARCH_READ_LIMITS);
  let partial = false;
  const soft = <T>(p: Promise<T>): Promise<T | null> =>
    p.catch((e: unknown) => {
      if (!(e instanceof ReadBudgetError)) throw e;
      partial = true;
      return null;
    });
  const timed = async <T>(p: Promise<T>): Promise<[T, number]> => {
    const t = performance.now();
    const v = await p;
    return [v, performance.now() - t];
  };

  const lexTerms = plan.lexTerms;
  const packCount =
    lexTerms.length === 0
      ? 0
      : packPaths(handle, [...lexTerms.map((t) => t.term), ...plan.excludeTerms]).length;
  const [[lex, lexMs], [dense, denseMs]] = await Promise.all([
    timed(
      lexTerms.length === 0
        ? Promise.resolve(null)
        : soft(searchLexical(source, handle, lexTerms, { excludeTerms: plan.excludeTerms })),
    ),
    timed(
      vector === null || plan.denseText.length === 0
        ? Promise.resolve(null)
        : soft(
            searchDense(source, handle, hot.centroids, vector, {
              maxReads: Math.max(0, WAVE_A_READS - packCount),
            }),
          ),
    ),
  ]);

  const lists: RankedList[] = [];
  if (lex !== null) lists.push({ name: "lex", ids: [...lex.ids], weight: plan.weights.lexical });
  if (dense !== null)
    lists.push({ name: "dense", ids: [...dense.ids], weight: plan.weights.dense });
  const fusedNoDiv = fuse(lists, []);
  const fused = diversify([...fusedNoDiv], hot.centroids.firstDoc);
  return {
    lex,
    dense,
    fused,
    fusedNoDiv,
    reads: source.reads,
    bytes: source.bytes,
    partial,
    ms: { lex: lexMs, dense: denseMs, total: performance.now() - t0 },
  };
}
