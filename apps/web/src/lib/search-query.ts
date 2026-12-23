/**
 * One search = one Worker call for ranked ids, then card blocks read from the static index
 * in parallel (each 512-doc block once). The result is what the page renders.
 */
import { type PaperSummary, summarize } from "@rpde/index-access";
import type { Card } from "@rpde/index-format";
import { keepPreviousData, queryOptions } from "@tanstack/react-query";
import type { IndexClient } from "./index-client.js";
import {
  type Explain,
  type SearchApi,
  type SearchResponse,
  type SearchState,
  toApiQuery,
} from "./search-api.js";

export interface Hit {
  readonly doc: number;
  readonly rank: number;
  readonly isNew: boolean;
  /** Paper-page key, for base-index papers. */
  readonly key: string | null;
  /** Source page, for new papers that have no page here yet. */
  readonly url: string | null;
  /** Null when the card block could not be read. */
  readonly paper: Omit<PaperSummary, "key"> | null;
  readonly snippet: string;
  readonly explain?: Explain;
}

export interface SearchResult {
  readonly response: SearchResponse;
  readonly hits: readonly Hit[];
  readonly terms: ReadonlySet<string>;
  /** Some cards could not be read (their rows show a short notice). */
  readonly missingCards: boolean;
}

export async function runSearch(
  api: SearchApi,
  getClient: () => Promise<IndexClient>,
  state: SearchState,
  signal?: AbortSignal,
): Promise<SearchResult> {
  // Open the index while the Worker ranks: both are needed, neither waits for the other.
  const [response, client] = await Promise.all([api(toApiQuery(state), signal), getClient()]);
  // Ids past the index (a response from a newer index version) have no card: skip them,
  // so one stale id cannot fail the whole block read.
  const nDocs = client.handle.manifest.corpus.n_docs;
  const baseDocs = response.results.filter((r) => !r.is_new && r.doc < nDocs).map((r) => r.doc);
  let cards = new Map<number, Card>();
  let missingCards = false;
  if (baseDocs.length > 0) {
    try {
      const got = await client.papers.cardsOf(baseDocs);
      cards = got.cards;
      missingCards = got.partial;
    } catch {
      missingCards = true;
    }
  }
  const first = (response.page - 1) * response.size;
  const hits = response.results.map((r, i): Hit => {
    const base = {
      doc: r.doc,
      rank: first + i + 1,
      isNew: r.is_new,
      ...(r.explain ? { explain: r.explain } : {}),
    };
    if (r.is_new) {
      const c = r.card;
      return {
        ...base,
        key: null,
        url: c?.url ?? null,
        snippet: c?.snippet ?? "",
        paper: c
          ? {
              title: c.title,
              authors: c.authors,
              nAuthors: c.n_authors,
              venue: c.venue,
              year: c.year === 0 ? null : c.year,
              cites: c.cites,
              openAccess: c.is_oa,
              retracted: c.retracted,
              preprint: false,
            }
          : null,
      };
    }
    const card = cards.get(r.doc);
    if (card === undefined) {
      missingCards = true;
      return { ...base, key: null, url: null, snippet: "", paper: null };
    }
    const { key, ...paper } = summarize(card);
    return { ...base, key, url: null, snippet: card.snippet, paper };
  });
  return { response, hits, terms: new Set(response.query.terms), missingCards };
}

export function searchQuery(
  api: SearchApi,
  getClient: () => Promise<IndexClient>,
  state: SearchState,
) {
  return queryOptions({
    queryKey: ["search", toApiQuery(state)],
    queryFn: ({ signal }) => runSearch(api, getClient, state, signal),
    enabled: state.q.trim() !== "",
    // The index is immutable per version; a minute matches the API's cache-control.
    staleTime: 60_000,
    // Keep the old page on screen while the next one loads (no flash between pages).
    placeholderData: keepPreviousData,
    retry: (n, e) => n < 1 && !(e instanceof Error && e.name === "SearchError"),
  });
}
