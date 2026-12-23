/**
 * Fusion and result shaping (doc 06 §3.4–§3.5, §6): weighted RRF over the candidate lists,
 * navigational pins, cluster diversification of the first page, alternative sorts and facets
 * over the pool. Pure functions over doc ids and the feature store.
 */
import type { HotSet } from "@rpde/index-access";
import { clusterOf, FEATURE_CHUNK_DOCS } from "@rpde/index-format";
import { type FusedCandidate, type RankedList, rrf } from "@rpde/ranking";

/** Result orders the API offers (doc 07 §2); all but relevance re-sort the fused pool. */
export const SORTS = ["relevance", "citations", "recent", "influential_now", "seminal"] as const;
export type Sort = (typeof SORTS)[number];

export const RRF_K = 60;
/** Results served from the top of the fused list (doc 07 §2: pages come from this pool). */
export const POOL = 200;
export const DIVERSIFY_TOP = 20;
export const DIVERSIFY_LAMBDA = 0.85;
/** Delta (new) papers have provisional ids from 2^31 (doc 04 §13). */
export const DELTA_ID_BASE = 2 ** 31;

export interface PoolEntry extends FusedCandidate {
  /** Pinned by a navigational id in the query. */
  pinned: boolean;
}

export function fuse(lists: readonly RankedList[], pins: readonly number[]): PoolEntry[] {
  const fused = rrf(lists, RRF_K, POOL);
  const pinned = new Set(pins);
  const head: PoolEntry[] = pins.map((id) => {
    const hit = fused.find((c) => c.id === id);
    return { id, score: hit?.score ?? 0, ranks: hit?.ranks ?? {}, pinned: true };
  });
  const rest = fused.filter((c) => !pinned.has(c.id)).map((c) => ({ ...c, pinned: false }));
  return [...head, ...rest].slice(0, POOL);
}

/**
 * Greedy cluster diversification of the first DIVERSIFY_TOP places: each pick maximises
 * score × λ^(papers already picked from the same IVF cluster). A base paper's cluster is
 * implied by its id range; delta papers and pins are never penalised or moved.
 */
export function diversify(pool: PoolEntry[], firstDoc: Uint32Array): PoolEntry[] {
  const cluster = (e: PoolEntry): number =>
    e.id >= DELTA_ID_BASE ? -1 : clusterOf(firstDoc, e.id);
  const out: PoolEntry[] = [];
  const left = [...pool];
  const seen = new Map<number, number>();
  while (out.length < DIVERSIFY_TOP && left.length > 0) {
    let best = 0;
    let bestScore = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < left.length; i++) {
      const e = left[i] as PoolEntry;
      if (e.pinned) {
        best = i;
        break;
      }
      const c = cluster(e);
      const s = c < 0 ? e.score : e.score * DIVERSIFY_LAMBDA ** (seen.get(c) ?? 0);
      if (s > bestScore) {
        bestScore = s;
        best = i;
      }
    }
    const [pick] = left.splice(best, 1) as [PoolEntry];
    const c = cluster(pick);
    if (c >= 0) seen.set(c, (seen.get(c) ?? 0) + 1);
    out.push(pick);
  }
  return [...out, ...left];
}

/** Re-sort the pool by a feature, keeping relevance order among ties and pins on top. */
export function sortPool(pool: PoolEntry[], sort: Sort, hot: HotSet): PoolEntry[] {
  if (sort === "relevance") return pool;
  const key = (id: number): number => {
    const chunk = id >= DELTA_ID_BASE ? null : hot.chunkOf(id);
    if (chunk === null) return -1;
    const i = id & (FEATURE_CHUNK_DOCS - 1);
    switch (sort) {
      case "citations":
        return chunk.citesLog(i);
      case "recent":
        return chunk.year(i);
      case "influential_now":
        return chunk.velocity(i);
      case "seminal":
        return chunk.citerankP(i);
      default:
        return sort satisfies never;
    }
  };
  const rank = new Map(pool.map((e, i) => [e.id, i]));
  return [...pool].sort(
    (a, b) =>
      Number(b.pinned) - Number(a.pinned) ||
      key(b.id) - key(a.id) ||
      (rank.get(a.id) as number) - (rank.get(b.id) as number),
  );
}

export interface Facets {
  /** [year, count], newest first. */
  readonly year: [number, number][];
  /** [field id, count], most frequent first. */
  readonly field: [number, number][];
}

/** Facet counts over the pool (base papers whose feature chunk is loaded). */
export function facets(pool: readonly PoolEntry[], hot: HotSet): Facets {
  const years = new Map<number, number>();
  const fields = new Map<number, number>();
  for (const e of pool) {
    const chunk = e.id >= DELTA_ID_BASE ? null : hot.chunkOf(e.id);
    if (chunk === null) continue;
    const i = e.id & (FEATURE_CHUNK_DOCS - 1);
    const y = chunk.year(i);
    if (y > 0) years.set(y, (years.get(y) ?? 0) + 1);
    const f = chunk.field(i);
    if (f > 0) fields.set(f, (fields.get(f) ?? 0) + 1);
  }
  return {
    year: [...years].sort((a, b) => b[0] - a[0]),
    field: [...fields].sort((a, b) => b[1] - a[1] || a[0] - b[0]),
  };
}
