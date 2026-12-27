/**
 * The order a page of results is shown in: the ranker's, then the cross-encoder's once it has
 * arrived, with a paper whose whole title was typed always first (ADR-044), and without the
 * papers that visibly contain an excluded phrase (ADR-063). One function, so the page and the
 * daily site check agree.
 */
import { promoteExactTitle } from "@rpde/search";
import { applyRefined, type Refined } from "./rerank.js";
import type { SearchState } from "./search-api.js";
import type { Hit } from "./search-query.js";

export function displayOrder(
  hits: readonly Hit[],
  refined: Refined | null,
  state: Pick<SearchState, "q" | "sort" | "page">,
): readonly Hit[] {
  const ordered = refined === null ? hits : applyRefined(hits, refined);
  // Excluded rows leave only here: the cross-encoder needs every row it was promised.
  const firstRank = hits[0]?.rank ?? 1;
  const base = ordered.some((h) => h.excluded)
    ? ordered.filter((h) => !h.excluded).map((h, i) => ({ ...h, rank: firstRank + i }))
    : ordered;
  // Other sort orders are the reader's choice, and page 2 must not start with a title match.
  if ((state.sort ?? "relevance") !== "relevance" || (state.page ?? 1) !== 1) return base;
  const out = promoteExactTitle(state.q, base, (h) => h.paper?.title ?? null);
  return out === base ? base : out.map((h, i) => ({ ...h, rank: i + 1 }));
}
