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
import { EMBED_DIM, EMBED_MODEL, embedderMatches, QUERY_INSTRUCTION } from "../embedder.js";
import { ProblemError } from "../http/problem.js";
import { tryGetIndex } from "../index-state.js";
import { type Ctx, Timer } from "./common.js";
import type { SearchDeps } from "./route.js";

export const MAX_QUERY_CHARS = 500;

export interface EmbedResponse {
  readonly model: string;
  readonly dim: number;
  readonly query_instruction: string;
  /** Base64 little-endian float16, `dim` values; null when there is no vector. */
  readonly vector: string | null;
  readonly degraded: readonly string[];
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
    if (text.length === 0) {
      body = out(null);
    } else if (index !== null && !embedderMatches(index.handle.manifest.vector)) {
      body = out(null, ["dense"]);
      c.header("x-embed-source", "none");
    } else {
      const emb = await timer.mark("embed", deps.embedder(c.env).embed(text, c.executionCtx));
      body = emb.ok
        ? out(encodeVectorB64(emb.vector))
        : out(null, [emb.reason === "budget" ? "dense_budget" : "dense"]);
      c.header("x-embed-source", emb.ok ? emb.source : "none");
    }
    c.header("server-timing", timer.header());
    // The vector of a given text never changes within a deployed model: cache it in the
    // browser. Failures are not cached.
    c.header("cache-control", body.vector === null ? "no-store" : "private, max-age=86400");
    return c.json(body);
  };
}
