/**
 * `GET /v1/search/embed?q=` (doc 07 §2.1, ADR-031): the query vector for a search the browser
 * retrieves itself. The embedding stays on the server because it needs Workers AI, the
 * neuron budget (BudgetDO) and the caches (ADR-028). The vector space (model, dimension,
 * instruction) is returned with it, so the browser can refuse a vector that does not match
 * its index (ADR-030).
 *
 * Failures are values, as in `GET /v1/search`: `vector: null` with a `degraded` reason, and
 * the browser answers lexically. When the deployed index was built with another embedder than
 * this Worker's, no neurons are spent: the vector could not be used anyway.
 */
import { encodeVectorB64 } from "@rpde/codecs";
import { plan as makePlan } from "@rpde/query-parser";
import { wireScore } from "@rpde/ranking";
import { EMBED_DIM, EMBED_MODEL, embedderMatches, QUERY_INSTRUCTION } from "../embedder.js";
import { ProblemError } from "../http/problem.js";
import { visitor } from "../http/protect.js";
import { tryGetIndex } from "../index-state.js";
import { type Ctx, log, Timer } from "./common.js";
import { newPapersDb } from "./delta.js";
import { type ScoredIds, searchDeltaDense } from "./delta-dense.js";
import type { SearchDeps } from "./route.js";

export const MAX_QUERY_CHARS = 500;

export interface EmbedResponse {
  readonly model: string;
  readonly dim: number;
  readonly query_instruction: string;
  /** Base64 little-endian float16, `dim` values; null when there is no vector. */
  readonly vector: string | null;
  readonly degraded: readonly string[];
  /** New papers near the query (ADR-040), for the browser to pass on to `/rank`. */
  readonly delta_dense?: ScoredIds;
}

export function embedRoute(deps: SearchDeps) {
  return async (c: Ctx): Promise<Response> => {
    const q = (new URL(c.req.url).searchParams.get("q") ?? "").trim();
    if (q.length === 0) throw new ProblemError("validation-error", "q: q is required");
    if (q.length > MAX_QUERY_CHARS) {
      throw new ProblemError("validation-error", `q: q is at most ${MAX_QUERY_CHARS} characters`);
    }
    const timer = new Timer();
    const text = makePlan(q).denseText;
    const out = (vector: string | null, degraded: string[] = []): EmbedResponse => ({
      model: EMBED_MODEL,
      dim: EMBED_DIM,
      query_instruction: QUERY_INSTRUCTION,
      vector,
      degraded,
    });

    let body: EmbedResponse;
    const index = text.length === 0 ? null : await tryGetIndex(c.env);
    // The rank step of this search follows in a moment and needs the paper features. A fresh
    // isolate loads them here, on this request's CPU, not on top of the ranking's.
    if (index !== null && index.hot.features === null) {
      c.executionCtx.waitUntil(index.hot.loadFeatures().catch(() => {})); // rank reports it
    }
    if (text.length === 0) {
      body = out(null);
    } else if (index !== null && !embedderMatches(index.handle.manifest.vector)) {
      body = out(null, ["dense"]);
      c.header("x-embed-source", "none");
    } else {
      const emb = await timer.mark(
        "embed",
        deps.embedder(c.env).embed(text, c.executionCtx, visitor(c.req)),
      );
      if (emb.ok) {
        const db = newPapersDb(c.env);
        const none: ScoredIds = { ids: [], scores: [] };
        const delta =
          db === null
            ? none
            : await timer
                .mark("delta", searchDeltaDense(db, emb.vector))
                .catch((e: unknown): ScoredIds => {
                  log("warn", "delta vectors failed", c.get("requestId"), e);
                  return none;
                });
        body = {
          ...out(encodeVectorB64(emb.vector)),
          ...(delta.ids.length === 0
            ? {}
            : { delta_dense: { ids: delta.ids, scores: delta.scores.map(wireScore) } }),
        };
      } else {
        body = out(null, [emb.reason === "budget" ? "dense_budget" : "dense"]);
      }
      c.header("x-embed-source", emb.ok ? emb.source : "none");
    }
    c.header("server-timing", timer.header());
    // The vector of a given text never changes within a deployed model: cache it in the
    // browser. The new papers near it do, so an answer with some lives an hour. Failures are
    // not cached.
    const age = body.delta_dense === undefined ? 86_400 : 3600;
    c.header("cache-control", body.vector === null ? "no-store" : `private, max-age=${age}`);
    return c.json(body);
  };
}
