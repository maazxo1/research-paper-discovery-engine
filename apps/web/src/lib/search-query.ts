/**
 * One search = ranked ids from the search API (retrieval in the browser, ranking in the
 * Worker; ADR-031), then card blocks read from the static index (each 512-doc block once).
 * The result is what the page renders, and it is rendered progressively: an early
 * keyword-only answer as soon as it arrives, then rows as their card blocks arrive (the block
 * of the top result is read first), then the complete page.
 */
import { type PaperSummary, summarize } from "@rpde/index-access";
import type { Card } from "@rpde/index-format";
import { containsGroup, plan, type TermGroup } from "@rpde/query-parser";
import { keepPreviousData, queryOptions } from "@tanstack/react-query";
import type { IndexClient } from "./index-client.js";
import {
  type Explain,
  type SearchApi,
  type SearchResponse,
  type SearchState,
  toApiQuery,
} from "./search-api.js";
import { yieldToMain } from "./yield.js";

export interface Hit {
  readonly doc: number;
  readonly rank: number;
  readonly isNew: boolean;
  /** Paper-page key, for base-index papers. */
  readonly key: string | null;
  /** Source page, for new papers that have no page here yet. */
  readonly url: string | null;
  /** Null while the card is loading (`loading`) or when its block could not be read. */
  readonly paper: Omit<PaperSummary, "key"> | null;
  /** The card block is still being read: the row is a placeholder. */
  readonly loading: boolean;
  readonly snippet: string;
  /** Its title or snippet has an excluded word or phrase: not shown (`displayOrder`). */
  readonly excluded?: boolean;
  readonly explain?: Explain;
}

export interface SearchResult {
  readonly response: SearchResponse;
  readonly hits: readonly Hit[];
  readonly terms: ReadonlySet<string>;
  /** Some cards could not be read (their rows show a short notice). */
  readonly missingCards: boolean;
  /** Some cards are still loading. */
  readonly loading: boolean;
}

export async function runSearch(
  api: SearchApi,
  getClient: () => Promise<IndexClient>,
  state: SearchState,
  signal?: AbortSignal,
  onPartial?: (r: SearchResult) => void,
): Promise<SearchResult> {
  // A search starts from a submit or a navigation; let the browser render the page change
  // first, so query parsing and the first index reads do not lengthen that event's task.
  await yieldToMain();
  if (signal?.aborted) throw signal.reason ?? new DOMException("aborted", "AbortError");
  const exclude = plan(state.q).excludeGroups;
  // Once the full answer is in, nothing from the early keyword-only answer may replace it.
  let final = false;
  const show = (r: SearchResult) => {
    if (!signal?.aborted) onPartial?.(r);
  };
  const early =
    onPartial === undefined
      ? undefined
      : (response: SearchResponse) => {
          void getClient()
            .then((client) =>
              toResult(
                response,
                client,
                (r) => {
                  if (!final) show(r);
                },
                exclude,
              ),
            )
            .then((r) => {
              if (!final) show(r);
            })
            .catch(() => {}); // the full answer reports failures
        };
  // Open the index while the search runs: both are needed, neither waits for the other.
  const [response, client] = await Promise.all([
    api(toApiQuery(state), signal, early),
    getClient(),
  ]);
  final = true;
  return toResult(response, client, onPartial === undefined ? undefined : show, exclude);
}

/**
 * Reads the cards of a response's base-index results and builds the page's rows. With
 * `onProgress`, rows are reported as they become displayable: first all placeholders, then
 * after each card block.
 */
export async function toResult(
  response: SearchResponse,
  client: IndexClient,
  onProgress?: (r: SearchResult) => void,
  /** Papers whose title or snippet contains one of these are marked as excluded. */
  exclude: readonly TermGroup[] = [],
): Promise<SearchResult> {
  // Ids past the index (a response from a newer index version) have no card: skip them,
  // so one stale id cannot fail the whole block read.
  const nDocs = client.handle.manifest.corpus.n_docs;
  const baseDocs = response.results.filter((r) => !r.is_new && r.doc < nDocs).map((r) => r.doc);
  const build = (
    cards: ReadonlyMap<number, Card>,
    partialRead: boolean,
    reading: ReadonlySet<number> | null,
  ) => buildResult(response, cards, partialRead, reading, exclude);
  if (baseDocs.length === 0) return build(new Map(), false, null);
  const reading = new Set(baseDocs);
  onProgress?.(build(new Map(), false, reading));
  try {
    const got = await client.papers.cardsOf(
      baseDocs,
      onProgress === undefined ? undefined : (cards) => onProgress(build(cards, false, reading)),
    );
    return build(got.cards, got.partial, null);
  } catch {
    return build(new Map(), true, null);
  }
}

function buildResult(
  response: SearchResponse,
  cards: ReadonlyMap<number, Card>,
  partialRead: boolean,
  /** The docs whose cards are being read now; null once reading is over. */
  reading: ReadonlySet<number> | null,
  exclude: readonly TermGroup[],
): SearchResult {
  let missingCards = partialRead;
  let stillLoading = false;
  const excluded = (title: string, snippet: string) =>
    containsGroup(title, exclude) || containsGroup(snippet, exclude) ? { excluded: true } : {};
  const first = (response.page - 1) * response.size;
  const hits = response.results.map((r, i): Hit => {
    const base = {
      doc: r.doc,
      rank: first + i + 1,
      isNew: r.is_new,
      loading: false,
      ...(r.explain ? { explain: r.explain } : {}),
    };
    if (r.is_new) {
      const c = r.card;
      return {
        ...base,
        key: null,
        url: c?.url ?? null,
        snippet: c?.snippet ?? "",
        ...(c ? excluded(c.title, c.snippet) : {}),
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
      const loading = reading?.has(r.doc) ?? false;
      if (loading) stillLoading = true;
      else missingCards = true;
      return { ...base, key: null, url: null, snippet: "", paper: null, loading };
    }
    const { key, ...paper } = summarize(card);
    return {
      ...base,
      key,
      url: null,
      snippet: card.snippet,
      paper,
      loading: false,
      ...excluded(card.title, card.snippet),
    };
  });
  return {
    response,
    hits,
    terms: new Set(response.query.terms),
    missingCards,
    loading: stillLoading,
  };
}

export function searchQuery(
  api: SearchApi,
  getClient: () => Promise<IndexClient>,
  state: SearchState,
) {
  return queryOptions({
    queryKey: ["search", toApiQuery(state)],
    queryFn: ({ signal, client: queryClient, queryKey }) =>
      runSearch(api, getClient, state, signal, (partial) =>
        queryClient.setQueryData(queryKey, partial),
      ),
    enabled: state.q.trim() !== "",
    // The index is immutable per version; a minute matches the API's cache-control.
    staleTime: 60_000,
    // Keep the old page on screen while the next one loads (no flash between pages).
    placeholderData: keepPreviousData,
    retry: (n, e) => n < 1 && !(e instanceof Error && e.name === "SearchError"),
  });
}
