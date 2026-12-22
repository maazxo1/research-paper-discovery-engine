/** One ranked candidate list entering fusion. `ids` are in rank order (best first). */
export interface RankedList {
  readonly name: string;
  readonly ids: ArrayLike<number>;
  readonly weight: number;
}

export interface FusedCandidate {
  id: number;
  score: number;
  /** 1-based rank per list name; absent if the doc was not in that list. */
  ranks: Record<string, number>;
}

/**
 * Weighted Reciprocal Rank Fusion: score(d) = Σ_r w_r / (k + rank_r(d)).
 * Deterministic: ties are broken by ascending id. Spec: docs/06-search-ranking.md §3.5.
 */
export function rrf(lists: readonly RankedList[], k = 60, limit = 150): FusedCandidate[] {
  const byId = new Map<number, FusedCandidate>();
  for (const { name, ids, weight } of lists) {
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i] as number;
      let c = byId.get(id);
      if (c === undefined) {
        c = { id, score: 0, ranks: {} };
        byId.set(id, c);
      }
      // A doc listed twice in the same list counts once, at its best rank.
      if (c.ranks[name] !== undefined) continue;
      c.score += weight / (k + i + 1);
      c.ranks[name] = i + 1;
    }
  }
  return [...byId.values()].sort((a, b) => b.score - a.score || a.id - b.id).slice(0, limit);
}
