/**
 * `GET /v1/search` (doc 07 §2, doc 06 §1–§3, §6).
 *
 *   parse     params + query plan (pure, ~0.1 ms)
 *   wave A    lexical packs ∥ query embedding → dense clusters ∥ navigational id lookups
 *   delta     D1 FTS for new papers, after lexical (its match guard needs base df)
 *   shape     load the candidates' feature chunks, post-filter, RRF, sort, facets
 *
 * Every engine failure degrades instead of failing the search: the response lists what is
 * missing in `degraded` (doc 07 §2). Reads go through one per-request budget (doc 04 §2.1).
 */
import {
  BudgetedSource,
  IndexUnavailableError,
  PaperReader,
  ReadBudgetError,
  SEARCH_READ_LIMITS,
} from "@rpde/index-access";
import { FEATURE_CHUNK_DOCS } from "@rpde/index-format";
import { plan as makePlan } from "@rpde/query-parser";
import type { RankedList } from "@rpde/ranking";
import {
  AccumulatorPool,
  DELTA_ID_BASE,
  type DenseResult,
  facets,
  fuse,
  type LexicalResult,
  packPaths,
  searchDense,
  searchLexical,
  sortPool,
} from "@rpde/search";
import type { Context } from "hono";
import type { Embedder } from "../embed.js";
import { EMBED_MODEL, embedderMatches } from "../embedder.js";
import { ProblemError } from "../http/problem.js";
import { getIndex } from "../index-state.js";
import { type DeltaResult, searchDelta } from "./delta.js";
import { acceptFor, buildFilter, passes } from "./filters.js";
import { parseSearchParams } from "./params.js";

/** Wave A reads shared by lexical packs and dense clusters (doc 04 §2.1). */
export const WAVE_A_READS = 20;
const MAX_PINS = 3;
/** Lexical score tables, reused by the isolate's searches (one per in-flight search). */
const accumulators = new AccumulatorPool();

export interface SearchDeps {
  embedder(env: Env): Embedder;
}

type Ctx = Context<{ Bindings: Env; Variables: { requestId: string } }>;

class Timer {
  private readonly t0 = performance.now();
  private readonly parts: string[] = [];
  mark<T>(name: string, p: Promise<T>): Promise<T> {
    const start = performance.now();
    return p.finally(() =>
      this.parts.push(`${name};dur=${(performance.now() - start).toFixed(1)}`),
    );
  }
  header(): string {
    return [...this.parts, `total;dur=${(performance.now() - this.t0).toFixed(1)}`].join(", ");
  }
}

function log(level: "warn" | "error", msg: string, requestId: string, e: unknown): void {
  console[level](JSON.stringify({ level, msg, request_id: requestId, error: String(e) }));
}

export function searchRoute(deps: SearchDeps) {
  return async (c: Ctx): Promise<Response> => {
    const parsed = parseSearchParams(new URL(c.req.url));
    if (!parsed.ok) throw new ProblemError("validation-error", parsed.detail);
    const p = parsed.params;
    const requestId = c.get("requestId");

    let idx: Awaited<ReturnType<typeof getIndex>>;
    try {
      idx = await getIndex(c.env);
    } catch (e) {
      if (e instanceof IndexUnavailableError)
        throw new ProblemError("index-unavailable", e.message);
      throw e;
    }
    const { handle, hot } = idx;
    const timer = new Timer();
    const degraded = new Set<string>();
    let partial = false;

    const plan = makePlan(p.q);
    const { filter, warnings } = buildFilter(plan, p);
    warnings.push(...plan.warnings);
    if (plan.cites.length > 0 || plan.citedBy.length > 0) {
      warnings.push("cites: and citedby: are only supported in Deep Search");
    }
    const source = new BudgetedSource(idx.source, SEARCH_READ_LIMITS);
    const accept = acceptFor(hot, filter);
    const onEngineError = (engine: string) => (e: unknown) => {
      if (e instanceof ReadBudgetError) partial = true;
      else log("warn", `${engine} failed`, requestId, e);
      degraded.add(engine);
      return null;
    };

    // ---- wave A -------------------------------------------------------------------------
    const stage1 = hot.prepare();
    const lexTerms = plan.lexTerms;
    const packCount =
      lexTerms.length === 0
        ? 0
        : packPaths(handle, [...lexTerms.map((t) => t.term), ...plan.excludeTerms]).length;

    const lexP: Promise<LexicalResult | null> =
      lexTerms.length === 0
        ? Promise.resolve(null)
        : (() => {
            const accumulator = accumulators.acquire();
            return timer
              .mark(
                "lex",
                searchLexical(source, handle, lexTerms, {
                  excludeTerms: plan.excludeTerms,
                  accept,
                  accumulator,
                }),
              )
              .finally(() => accumulators.release(accumulator))
              .catch(onEngineError("lexical"));
          })();

    const denseP: Promise<DenseResult | null> =
      plan.denseText.length === 0
        ? Promise.resolve(null)
        : timer.mark(
            "dense",
            (async () => {
              if (!embedderMatches(handle.manifest.vector)) {
                // Query and paper vectors would come from different models: ranking by them
                // would be noise. Keyword search still answers (see ADR-030).
                log(
                  "error",
                  "index vectors do not match the query embedder",
                  requestId,
                  `index ${handle.manifest.vector.model}, worker ${EMBED_MODEL}`,
                );
                degraded.add("dense");
                return null;
              }
              const emb = await deps.embedder(c.env).embed(plan.denseText, c.executionCtx);
              if (!emb.ok) {
                degraded.add(emb.reason === "budget" ? "dense_budget" : "dense");
                return null;
              }
              await stage1;
              return searchDense(source, handle, hot.centroids, emb.vector, {
                accept,
                maxReads: Math.max(0, WAVE_A_READS - packCount),
              });
            })().catch(onEngineError("dense")),
          );

    const pinsP: Promise<number[]> = (async () => {
      if (plan.ids.length === 0) return [];
      const reader = new PaperReader(handle, source);
      const docs = await Promise.all(plan.ids.slice(0, MAX_PINS).map((k) => reader.resolve(k)));
      return docs.filter((d): d is number => d !== null);
    })().catch((e: unknown) => {
      onEngineError("navigational")(e);
      return [];
    });

    const deltaP: Promise<DeltaResult | null> = lexP.then((lex) =>
      timer
        .mark(
          "delta",
          searchDelta(c.env.DB, plan, lex?.df ?? new Map(), handle.manifest.corpus.n_docs, filter),
        )
        .then((d) => {
          if (d.skipped === "guard") degraded.add("delta_lexical");
          return d;
        })
        .catch(onEngineError("delta")),
    );

    const [lex, dense, pins, delta] = await Promise.all([lexP, denseP, pinsP, deltaP]);
    try {
      await stage1;
    } catch (e) {
      // Without centroids the dense list is already missing; features below degrade the same.
      onEngineError("hot_set")(e);
    }

    // ---- shape --------------------------------------------------------------------------
    if (lex?.stats.partialExclusion) degraded.add("partial-exclusion");
    const base = new Set<number>([...(lex?.ids ?? []), ...(dense?.ids ?? []), ...pins]);
    const prep = await hot.prepare(base).catch((e: unknown) => {
      onEngineError("features")(e);
      return { warming: true, loaded: [] };
    });
    if (prep.warming) degraded.add("warming");
    const keep = (id: number): boolean => {
      if (id >= DELTA_ID_BASE) return true;
      const chunk = hot.chunkOf(id);
      return chunk === null || passes(filter, chunk, id & (FEATURE_CHUNK_DOCS - 1));
    };
    const lists: RankedList[] = [];
    if (lex !== null) {
      lists.push({ name: "lex", ids: [...lex.ids].filter(keep), weight: plan.weights.lexical });
    }
    if (dense !== null) {
      lists.push({ name: "dense", ids: [...dense.ids].filter(keep), weight: plan.weights.dense });
    }
    if (delta !== null && delta.ids.length > 0) {
      lists.push({ name: "delta", ids: delta.ids, weight: plan.weights.lexical });
    }
    if (p.mode === "standard" && handle.manifest.ltr === undefined) degraded.add("ltr");

    // No cluster diversification: it cost recall and nDCG on LitSearch (ADR-029).
    let pool = fuse(lists, pins.filter(keep));
    if (p.sort !== "relevance") pool = sortPool(pool, p.sort, hot);

    const start = (p.page - 1) * p.size;
    const page = pool.slice(start, start + p.size);
    const results = page.map((e) => {
      const isNew = e.id >= DELTA_ID_BASE;
      return {
        doc: e.id,
        is_new: isNew,
        card: isNew ? (delta?.cards.get(e.id) ?? null) : null,
        ...(p.explain
          ? {
              explain: {
                pinned: e.pinned,
                lex_rank: e.ranks.lex ?? null,
                dense_rank: e.ranks.dense ?? null,
                delta_rank: e.ranks.delta ?? null,
                rrf: Number(e.score.toFixed(6)),
              },
            }
          : {}),
      };
    });

    c.header("x-index-version", String(handle.v));
    c.header("server-timing", timer.header());
    c.header("cache-control", "private, max-age=60");
    return c.json({
      index_version: handle.v,
      query: {
        raw: p.q,
        class: plan.class,
        terms: lexTerms.map((t) => t.term),
        filters: {
          ...filter,
          fields: filter.fields === undefined ? undefined : [...filter.fields],
          subfields: filter.subfields === undefined ? undefined : [...filter.subfields],
        },
        warnings,
      },
      degraded: [...degraded].sort(),
      partial,
      pool: pool.length,
      page: p.page,
      size: p.size,
      results,
      facets: facets(pool, hot),
      ...(p.explain
        ? {
            stats: {
              reads: source.reads,
              bytes: source.bytes,
              lexical: lex?.stats ?? null,
              dense: dense?.stats ?? null,
              delta_rows_read: delta?.rowsRead ?? 0,
              features_loaded: prep.loaded.length,
            },
          }
        : {}),
    });
  };
}
