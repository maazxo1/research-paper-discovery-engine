/**
 * Refinement of the first page by the Worker's cross-encoder (doc 06 §6–7, plan step 3.8).
 * When a search response carries a `rerank_token`, the page is shown at once in the learned
 * ranker's order; this sends the titles and snippets already on screen and, if a better order
 * comes back in time, the page reorders. Every failure keeps the order the reader has.
 */
import { queryOptions } from "@tanstack/react-query";
import type { Hit } from "./search-query.js";

/** Longer than the Worker's own 600 ms model timeout, for the network round trip. */
export const REFINE_TIMEOUT_MS = 2500;
const MAX_TITLE = 300;
const MAX_SNIPPET = 320;

export interface Refined {
  /** Doc ids in refined order. */
  readonly order: readonly number[];
}

/** Cuts at the last word boundary that fits (the Worker refuses longer fields). */
export function clip(text: string, max: number): string {
  if (text.length <= max) return text;
  const cut = text.slice(0, max);
  const space = cut.lastIndexOf(" ");
  return space > max / 2 ? cut.slice(0, space) : cut;
}

/** The request items for `docs`, from the rows on screen; null if one is missing. */
export function rerankItems(
  docs: readonly number[],
  hits: readonly Hit[],
): { doc: number; title: string; snippet: string }[] | null {
  const byDoc = new Map(hits.map((h) => [h.doc, h]));
  const items = [];
  for (const doc of docs) {
    const h = byDoc.get(doc);
    if (h?.paper == null) return null;
    items.push({
      doc,
      title: clip(h.paper.title, MAX_TITLE),
      snippet: clip(h.snippet, MAX_SNIPPET),
    });
  }
  return items;
}

export type Fetcher = (input: string, init: RequestInit) => Promise<Response>;

export async function refine(
  token: string,
  items: readonly { doc: number; title: string; snippet: string }[],
  signal?: AbortSignal,
  doFetch: Fetcher = (i, init) => fetch(i, init),
): Promise<Refined | null> {
  const timeout = AbortSignal.timeout(REFINE_TIMEOUT_MS);
  const res = await doFetch("/v1/search/rerank", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ rerank_token: token, items }),
    signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
  });
  if (!res.ok) return null;
  const body = (await res.json()) as { order?: unknown; degraded?: unknown };
  const order = body.order;
  if (!Array.isArray(order) || (Array.isArray(body.degraded) && body.degraded.length > 0)) {
    return null;
  }
  const want = new Set(items.map((i) => i.doc));
  if (order.length !== want.size || !order.every((d) => want.has(d as number))) return null;
  return { order: order as number[] };
}

/**
 * The page's rows in refined order: the reranked docs fill the slots they held, in the new
 * order; every other row (new papers, identifier matches) stays where it was. Ranks follow
 * the new positions.
 */
export function applyRefined(hits: readonly Hit[], refined: Refined): Hit[] {
  const set = new Set(refined.order);
  const byDoc = new Map(hits.map((h) => [h.doc, h]));
  const next = refined.order.map((d) => byDoc.get(d)).filter((h): h is Hit => h !== undefined);
  let k = 0;
  const firstRank = hits[0]?.rank ?? 1;
  return hits.map((h, i) => {
    const row = set.has(h.doc) ? (next[k++] as Hit) : h;
    return { ...row, rank: firstRank + i };
  });
}

export function refineQuery(
  token: string | undefined,
  items: ReturnType<typeof rerankItems>,
  doFetch?: Fetcher,
) {
  return queryOptions({
    queryKey: ["refine", token],
    queryFn: ({ signal }) =>
      refine(token as string, items ?? [], signal, doFetch).catch(() => null),
    enabled: token !== undefined && items !== null,
    // A token reranks once: never refetch it.
    staleTime: Number.POSITIVE_INFINITY,
    gcTime: 5 * 60_000,
    retry: false,
  });
}
