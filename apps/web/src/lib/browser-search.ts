/**
 * The web app's search (ADR-031): retrieval runs here, in the browser, over the static index
 * files (free, HTTP-cached); the Worker only embeds the query and ranks the candidates.
 *
 *   t0       parse the query · GET /v1/search/embed (the vector) · read the lexical packs
 *   lexical  done → if the vector is late, rank the keyword list now and show it
 *            (`degraded: ["dense_pending"]`), then keep going
 *   dense    vector → probe clusters → read cluster files → score
 *   rank     POST /v1/search/rank: filters, delta papers, RRF, sort, facets, page
 *
 * If retrieval itself breaks (the index cannot be opened, both engines fail), the search
 * falls back to the server's `GET /v1/search`, so a reader always gets results.
 */
import { decodeVectorB64 } from "@rpde/codecs";
import { plan as makePlan } from "@rpde/query-parser";
import { wireScore } from "@rpde/ranking";
import {
  AccumulatorPool,
  BROWSER_BUDGET,
  BROWSER_FILTERED_BUDGET,
  type DenseResult,
  type LexicalResult,
  retrieve,
} from "@rpde/search";
import type { GetIndexClient, IndexClient } from "./index-client.js";
import { problemOf, type SearchApi, SearchError, type SearchResponse } from "./search-api.js";

/** How long keyword results wait for the dense side before they are shown on their own. */
export const DENSE_GRACE_MS = 800;
/** Navigational ids resolved per search (same as the Worker). */
const MAX_PINS = 3;
/** Query parameters that restrict results (the browser then over-fetches; ADR-031). */
const FILTER_PARAMS = [
  "year_min",
  "year_max",
  "field",
  "subfield",
  "oa",
  "type",
  "min_citations",
] as const;

export interface BrowserSearchDeps {
  readonly getClient: GetIndexClient;
  /** `fetch` for the Worker's endpoints (tests pass their own). */
  readonly fetch?: typeof globalThis.fetch;
  /** The server-side search, used when retrieval in the browser fails. */
  readonly fallback: SearchApi;
  readonly denseGraceMs?: number;
}

interface EmbedResponse {
  readonly model: string;
  readonly dim: number;
  readonly query_instruction: string | null;
  readonly vector: string | null;
  readonly degraded: readonly string[];
  readonly delta_dense?: { readonly ids: readonly number[]; readonly scores: readonly number[] };
}

type DeltaDense = NonNullable<EmbedResponse["delta_dense"]>;

/** A failure of the browser's own retrieval (not of the Worker): use the fallback. */
class RetrievalError extends Error {
  override name = "RetrievalError";
}

const isAbort = (e: unknown): boolean => e instanceof Error && e.name === "AbortError";

export function browserSearchApi(deps: BrowserSearchDeps): SearchApi {
  const doFetch = deps.fetch ?? ((input, init) => globalThis.fetch(input, init));
  const grace = deps.denseGraceMs ?? DENSE_GRACE_MS;
  const accumulators = new AccumulatorPool();

  async function embed(
    q: string,
    client: IndexClient,
    signal: AbortSignal | undefined,
    degraded: Set<string>,
    onDelta: (d: DeltaDense) => void,
  ): Promise<Float32Array | null> {
    let res: Response;
    try {
      res = await doFetch(`/v1/search/embed?${new URLSearchParams({ q })}`, {
        headers: { accept: "application/json" },
        ...(signal ? { signal } : {}),
      });
    } catch (e) {
      if (isAbort(e)) throw e;
      degraded.add("dense");
      return null;
    }
    if (!res.ok) {
      degraded.add(res.status === 429 ? "dense_budget" : "dense");
      return null;
    }
    const body = (await res.json()) as EmbedResponse;
    for (const d of body.degraded) degraded.add(d);
    if (body.vector === null) return null;
    const space = client.handle.manifest.vector;
    if (
      body.model !== space.model ||
      body.dim !== space.dim ||
      body.query_instruction !== space.query_instruction
    ) {
      // The Worker embeds with another model than this index's (ADR-030): skip dense.
      degraded.add("dense");
      return null;
    }
    const v = decodeVectorB64(body.vector, space.dim);
    if (body.delta_dense !== undefined) onDelta(body.delta_dense);
    return v;
  }

  async function rank(
    query: string,
    body: Record<string, unknown>,
    signal: AbortSignal | undefined,
  ): Promise<SearchResponse> {
    const res = await doFetch(`/v1/search/rank?${query}`, {
      method: "POST",
      headers: { accept: "application/json", "content-type": "application/json" },
      body: JSON.stringify(body),
      ...(signal ? { signal } : {}),
    });
    if (res.ok) return (await res.json()) as SearchResponse;
    throw await problemOf(res);
  }

  async function search(
    query: string,
    signal: AbortSignal | undefined,
    onPartial: ((r: SearchResponse) => void) | undefined,
  ): Promise<SearchResponse> {
    const params = new URLSearchParams(query);
    const q = params.get("q") ?? "";
    let client: IndexClient;
    try {
      client = await deps.getClient();
    } catch (e) {
      throw new RetrievalError(`index unavailable: ${String(e)}`);
    }
    const plan = makePlan(q);
    const filtered = FILTER_PARAMS.some((k) => params.has(k));
    const degraded = new Set<string>();

    // New papers near the query, found by the Worker (ADR-040): passed on to the rank call.
    let deltaDense: DeltaDense | undefined;
    const vector =
      plan.denseText.length === 0
        ? Promise.resolve(null)
        : embed(q, client, signal, degraded, (d) => {
            deltaDense = d;
          });
    // Fail fast on abort; anything else is already a value (null + degraded).
    vector.catch(() => {});

    const pinsP = Promise.all(
      plan.ids.slice(0, MAX_PINS).map((k) => client.papers.resolve(k).catch(() => null)),
    ).then((docs) => docs.filter((d): d is number => d !== null));

    // The engines' scores travel with the ids (rounded by `wireScore`, as in training):
    // the Worker's learned ranker needs them.
    const body = (
      lex: LexicalResult | null,
      dense: DenseResult | null,
      extra: { degraded: readonly string[]; partial: boolean; reads: number; bytes: number },
      pins: readonly number[],
    ) => ({
      v: client.handle.v,
      lex: lex === null ? null : [...lex.ids],
      dense: dense === null ? null : [...dense.ids],
      ...(lex === null
        ? {}
        : {
            lex_scores: Array.from(lex.scores, wireScore),
            lex_title_hits: [...lex.titleHits],
          }),
      ...(dense === null ? {} : { dense_scores: Array.from(dense.scores, wireScore) }),
      ...(dense === null || deltaDense === undefined ? {} : { delta_dense: deltaDense }),
      pins,
      df: Object.fromEntries(lex?.df ?? []),
      degraded: extra.degraded,
      partial: extra.partial,
      reads: extra.reads,
      bytes: extra.bytes,
    });

    // Progressive results: once the keyword list is ready, give the vector side a short grace
    // period; if it is still running then, rank and show the keyword list on its own.
    let finished = false;
    const onLexical = (lex: LexicalResult | null) => {
      if (onPartial === undefined || lex === null) return;
      setTimeout(() => {
        if (finished || signal?.aborted) return;
        void pinsP
          .then((pins) =>
            rank(
              query,
              body(
                lex,
                null,
                {
                  degraded: [...degraded, "dense_pending"],
                  partial: false,
                  reads: 0,
                  bytes: 0,
                },
                pins,
              ),
              signal,
            ),
          )
          .then((r) => {
            if (!finished && !signal?.aborted) onPartial(r);
          })
          .catch(() => {}); // the final answer reports any failure
      }, grace);
    };

    const accumulator = accumulators.acquire();
    let r: Awaited<ReturnType<typeof retrieve>>;
    try {
      r = await retrieve(client.source, client.handle, plan, {
        budget: filtered ? BROWSER_FILTERED_BUDGET : BROWSER_BUDGET,
        vector,
        centroids: () => client.centroids(),
        accumulator,
        onLexical,
      });
    } finally {
      accumulators.release(accumulator);
    }
    if (signal?.aborted) throw signal.reason ?? new DOMException("aborted", "AbortError");
    for (const d of r.degraded) degraded.add(d);
    for (const e of r.errors) console.warn(`search: ${e.engine} failed`, e.error);
    if (r.lex === null && r.dense === null && r.errors.length > 0) {
      throw new RetrievalError("both engines failed");
    }
    if (r.lex?.stats.partialExclusion) degraded.add("partial-exclusion");
    const pins = await pinsP;
    try {
      return await rank(
        query,
        body(
          r.lex,
          r.dense,
          { degraded: [...degraded], partial: r.partial, reads: r.reads, bytes: r.bytes },
          pins,
        ),
        signal,
      );
    } finally {
      finished = true;
    }
  }

  return async (query, signal, onPartial) => {
    try {
      return await search(query, signal, onPartial);
    } catch (e) {
      if (isAbort(e)) throw e;
      if (e instanceof SearchError && e.status === 409) {
        // A new index was deployed since the manifest was read: reload it and retry once.
        deps.getClient.reset();
        return search(query, signal, onPartial);
      }
      if (e instanceof RetrievalError) {
        console.warn(`search: ${e.message}; using the server search`);
        return deps.fallback(query, signal);
      }
      throw e;
    }
  };
}
