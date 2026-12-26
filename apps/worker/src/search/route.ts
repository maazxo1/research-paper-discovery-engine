/**
 * `GET /v1/search` (doc 07 §2): the whole search on the server, for API clients and as the
 * web app's fallback. The web app normally retrieves in the browser and calls
 * `/v1/search/embed` and `/v1/search/rank` instead (ADR-031), because a full-budget search
 * does not fit the 10 ms of CPU Workers Free allows (spike 08). This path therefore uses the
 * smaller `SERVER_BUDGET`; its cost is measured and documented, not gated.
 *
 *   prepare   params + query plan
 *   retrieve  lexical packs ∥ query embedding → dense clusters ∥ navigational id lookups
 *   rank      delta segment, filters, RRF, sort, page, facets (shape.ts)
 */

import { PaperReader } from "@rpde/index-access";
import { wireLists } from "@rpde/ranking";
import { AccumulatorPool, retrieve, SERVER_BUDGET } from "@rpde/search";
import { rerankShareLeft } from "../budget.js";
import type { Embedder } from "../embed.js";
import { EMBED_MODEL, embedderMatches } from "../embedder.js";
import { visitor } from "../http/protect.js";
import { type Ctx, log, openIndexOr503, prepareSearch, Timer } from "./common.js";
import { newPapersDb } from "./delta.js";
import { type ScoredIds, searchDeltaDense } from "./delta-dense.js";
import { acceptFor } from "./filters.js";
import { rerankConfig } from "./rerank-token.js";
import { rankAndShape } from "./shape.js";

export const MAX_PINS = 3;
/** Lexical score tables, reused by the isolate's searches (one per in-flight search). */
const accumulators = new AccumulatorPool();

export interface SearchDeps {
  embedder(env: Env): Embedder;
}

export function searchRoute(deps: SearchDeps) {
  return async (c: Ctx): Promise<Response> => {
    const { params, plan, filter, warnings } = prepareSearch(
      new URL(c.req.url),
      SERVER_BUDGET.maxTerms,
    );
    const requestId = c.get("requestId");
    const idx = await openIndexOr503(c.env);
    const { handle, hot } = idx;
    const timer = new Timer();
    const degraded = new Set<string>();
    const warn = (msg: string, e: unknown) => log("warn", msg, requestId, e);

    // Stage 1 of the hot set (centroids) loads in parallel with the lexical reads.
    const stage1 = hot.prepare();
    stage1.catch(() => {}); // awaited by the dense side; a failure degrades dense only

    const vector = (async (): Promise<Float32Array | null> => {
      if (plan.denseText.length === 0) return null;
      if (!embedderMatches(handle.manifest.vector)) {
        // Query and paper vectors would come from different models (ADR-030).
        log(
          "error",
          "index vectors do not match the query embedder",
          requestId,
          `index ${handle.manifest.vector.model}, worker ${EMBED_MODEL}`,
        );
        degraded.add("dense");
        return null;
      }
      const emb = await timer.mark(
        "embed",
        deps.embedder(c.env).embed(plan.denseText, c.executionCtx, visitor(c.req)),
      );
      if (!emb.ok) {
        degraded.add(emb.reason === "budget" ? "dense_budget" : "dense");
        return null;
      }
      return emb.vector;
    })();

    const pinsP = (async (): Promise<number[]> => {
      if (plan.ids.length === 0) return [];
      const reader = new PaperReader(handle, idx.source);
      const docs = await Promise.all(plan.ids.slice(0, MAX_PINS).map((k) => reader.resolve(k)));
      return docs.filter((d): d is number => d !== null);
    })().catch((e: unknown) => {
      warn("navigational failed", e);
      degraded.add("navigational");
      return [];
    });

    const newPapers = newPapersDb(c.env);
    const deltaDense = vector
      .then((v) => (v === null || newPapers === null ? null : searchDeltaDense(newPapers, v)))
      .catch((e: unknown): ScoredIds | null => {
        warn("delta vectors failed", e);
        return null;
      });

    const accumulator = accumulators.acquire();
    const [r, pins] = await Promise.all([
      timer
        .mark(
          "retrieve",
          retrieve(idx.source, handle, plan, {
            budget: SERVER_BUDGET,
            vector,
            centroids: async () => {
              await stage1;
              return hot.centroids;
            },
            accept: acceptFor(hot, filter),
            accumulator,
          }),
        )
        .finally(() => accumulators.release(accumulator)),
      pinsP,
    ]);
    for (const d of r.degraded) degraded.add(d);
    for (const e of r.errors) warn(`${e.engine} failed`, e.error);
    if (r.lex?.stats.partialExclusion) degraded.add("partial-exclusion");

    const body = await rankAndShape({
      idx,
      db: newPapersDb(c.env),
      params,
      plan,
      filter,
      warnings,
      candidates: {
        lex: r.lex === null ? null : [...r.lex.ids],
        dense: r.dense === null ? null : [...r.dense.ids],
        pins,
        df: r.lex?.df ?? new Map(),
        terms: r.terms.map((t) => t.term),
        // Rounded as the browser sends them, so both paths give the model the same inputs.
        signals: wireLists({ lex: r.lex, dense: r.dense }),
        deltaDense: await deltaDense,
      },
      degraded,
      partial: r.partial,
      stats: {
        retrieval: "server",
        reads: r.reads,
        bytes: r.bytes,
        lexical: r.lex?.stats ?? null,
        dense: r.dense?.stats ?? null,
      },
      log: warn,
      time: (name, p) => timer.mark(name, p),
      rerank: rerankConfig(c.env, rerankShareLeft),
    });

    c.header("x-index-version", String(handle.v));
    c.header("server-timing", timer.header());
    c.header("cache-control", "private, max-age=60");
    return c.json(body);
  };
}
