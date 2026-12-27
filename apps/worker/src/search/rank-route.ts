/**
 * `POST /v1/search/rank?<search params>` (doc 07 §2.2, ADR-031): ranks candidates the browser
 * retrieved itself. The query string is the `GET /v1/search` one (same validation, same
 * response); the JSON body carries the candidate lists. The Worker adds what only it has:
 * the feature store (filters, sorts, facets, learned-ranker features) and the D1 delta segment.
 *
 * The body is untrusted input. Sizes and id ranges are checked; a client that sends other
 * candidates than the engines would have found can only change its own results. Terms are
 * taken from the server's own parse of `q`, never from the body.
 */
import type { RetrievedLists } from "@rpde/ranking";
import { BROWSER_BUDGET, BROWSER_FILTERED_BUDGET, DELTA_ID_BASE } from "@rpde/search";
import * as z from "zod/mini";
import { rerankShareLeft } from "../budget.js";
import { deepEnabled } from "../deep/routes.js";
import { readJson } from "../http/body.js";
import { ProblemError } from "../http/problem.js";
import { type Ctx, log, openIndexOr503, prepareSearch, Timer } from "./common.js";
import { newPapersDb } from "./delta.js";
import { DELTA_DENSE_TOP } from "./delta-dense.js";
import { rerankConfig } from "./rerank-token.js";
import { MAX_PINS } from "./route.js";
import { rankAndShape } from "./shape.js";

/** Largest body a valid request can have: 1,400 ids, their scores (6 significant digits,
 * `wireScore`) and title hits, and a few terms (~28 KB with filters). */
export const MAX_BODY_BYTES = 48 * 1024;

/** Degraded flags the browser may report about its own retrieval. */
export const CLIENT_DEGRADED = [
  "lexical",
  "dense",
  "dense_budget",
  "dense_rate",
  "dense_pending",
  "partial-exclusion",
  "navigational",
] as const;

/**
 * A list of at most `max` numbers that all pass `ok`. One plain loop: a schema per number cost
 * about a fifth of a ranking request's CPU, for the 1,400 numbers a body may hold (ADR-055).
 */
const numbers = (max: number, ok: (x: number) => boolean, message: string) =>
  z.custom<number[]>((xs) => {
    if (!Array.isArray(xs) || xs.length > max) return false;
    for (let i = 0; i < xs.length; i++) {
      const x: unknown = xs[i];
      if (typeof x !== "number" || !ok(x)) return false;
    }
    return true;
  }, message);

const isId = (x: number): boolean => Number.isSafeInteger(x) && x >= 0;
const isTitleHits = (x: number): boolean => Number.isInteger(x) && x >= 0 && x <= 255;
const isNewPaperId = (x: number): boolean =>
  Number.isInteger(x) && x >= DELTA_ID_BASE && x < 2 * DELTA_ID_BASE;

const ids = (max: number, name: string) =>
  numbers(max, isId, `${name}: at most ${max} ids, all whole numbers from 0`);

const scores = (max: number, name: string) =>
  numbers(max, Number.isFinite, `${name}: at most ${max} scores, all numbers`);

const Body = z.strictObject({
  /** The index version the candidates come from: doc ids are only meaningful within it. */
  v: z.int().check(z.positive()),
  lex: z.nullable(ids(BROWSER_FILTERED_BUDGET.lexK, "lex")),
  dense: z.nullable(ids(BROWSER_FILTERED_BUDGET.denseTop, "dense")),
  /** The engines' scores and title hits, aligned with `lex` / `dense` (learned ranker). */
  lex_scores: z.optional(scores(BROWSER_FILTERED_BUDGET.lexK, "lex_scores")),
  lex_title_hits: z.optional(
    numbers(
      BROWSER_FILTERED_BUDGET.lexK,
      isTitleHits,
      `lex_title_hits: at most ${BROWSER_FILTERED_BUDGET.lexK} counts from 0 to 255`,
    ),
  ),
  dense_scores: z.optional(scores(BROWSER_FILTERED_BUDGET.denseTop, "dense_scores")),
  /** New papers near the query, as `/embed` returned them (ADR-040). */
  delta_dense: z.optional(
    z.strictObject({
      ids: numbers(
        DELTA_DENSE_TOP,
        isNewPaperId,
        `delta_dense.ids: at most ${DELTA_DENSE_TOP} ids of new papers`,
      ),
      scores: scores(DELTA_DENSE_TOP, "delta_dense.scores"),
    }),
  ),
  pins: z._default(ids(MAX_PINS, "pins"), []),
  /** Base-index df of the query's lexical terms (the delta match guard). */
  df: z._default(z.record(z.string(), z.int().check(z.nonnegative())), {}),
  degraded: z._default(z.array(z.enum(CLIENT_DEGRADED)), []),
  partial: z._default(z.boolean(), false),
  /** What the browser read, echoed in `stats` with `explain=true`. */
  reads: z.optional(z.int().check(z.nonnegative())),
  bytes: z.optional(z.int().check(z.nonnegative())),
});
export type RankBody = z.infer<typeof Body>;

export async function readRankBody(c: Ctx, v: number, nDocs: number): Promise<RankBody> {
  const data = await readJson(c.req, Body, MAX_BODY_BYTES);
  if (data.v !== v) {
    // The browser read another index version (a deploy happened): its ids would name other
    // papers here. It reloads the manifest and retries.
    throw new ProblemError(
      "index-version-mismatch",
      `candidates are from index v${data.v}, serving v${v}`,
      {
        index_version: v,
      },
    );
  }
  const aligned = (
    name: string,
    xs: readonly number[] | undefined,
    to: readonly number[] | null,
  ) => {
    if (xs !== undefined && xs.length !== (to?.length ?? 0)) {
      throw new ProblemError("validation-error", `body.${name}: one value per candidate`);
    }
  };
  aligned("lex_scores", data.lex_scores, data.lex);
  aligned("lex_title_hits", data.lex_title_hits, data.lex);
  aligned("dense_scores", data.dense_scores, data.dense);
  aligned("delta_dense", data.delta_dense?.scores, data.delta_dense?.ids ?? null);
  for (const list of [data.lex ?? [], data.dense ?? [], data.pins]) {
    for (const id of list) {
      if (id >= nDocs) throw new ProblemError("validation-error", `body: doc ${id} out of range`);
    }
  }
  return data;
}

/**
 * The engines' lists with scores, for the learned ranker; null when the browser did not send
 * them (an older page), in which case the response is in RRF order with `degraded: ["ltr"]`.
 */
export function signalsOf(b: RankBody): RetrievedLists | null {
  if (b.lex !== null && (b.lex_scores === undefined || b.lex_title_hits === undefined)) return null;
  if (b.dense !== null && b.dense_scores === undefined) return null;
  return {
    lex:
      b.lex === null
        ? null
        : { ids: b.lex, scores: b.lex_scores ?? [], titleHits: b.lex_title_hits ?? [] },
    dense: b.dense === null ? null : { ids: b.dense, scores: b.dense_scores ?? [] },
  };
}

export function rankRoute() {
  return async (c: Ctx): Promise<Response> => {
    const { params, plan, filter, warnings } = prepareSearch(
      new URL(c.req.url),
      BROWSER_BUDGET.maxTerms,
    );
    const requestId = c.get("requestId");
    const idx = await openIndexOr503(c.env);
    const body = await readRankBody(c, idx.handle.v, idx.handle.manifest.corpus.n_docs);
    const timer = new Timer();
    const warn = (msg: string, e: unknown) => log("warn", msg, requestId, e);

    // The browser searched the plan's first `maxTerms` terms (BROWSER_BUDGET).
    const terms = plan.lexTerms.slice(0, BROWSER_BUDGET.maxTerms).map((t) => t.term);
    const df = new Map<string, number>();
    for (const t of terms) {
      const n = body.df[t];
      if (n !== undefined) df.set(t, n);
    }

    const out = await rankAndShape({
      idx,
      db: newPapersDb(c.env),
      params,
      plan,
      filter,
      warnings,
      candidates: {
        lex: body.lex,
        dense: body.dense,
        pins: body.pins,
        df,
        terms,
        signals: signalsOf(body),
        deltaDense: body.delta_dense ?? null,
      },
      degraded: new Set(body.degraded),
      partial: body.partial,
      stats: {
        retrieval: "browser",
        reads: body.reads ?? null,
        bytes: body.bytes ?? null,
      },
      log: warn,
      time: (name, p) => timer.mark(name, p),
      rerank: rerankConfig(c.env, rerankShareLeft),
    });

    c.header("x-index-version", String(idx.handle.v));
    c.header("server-timing", timer.header());
    c.header("cache-control", "private, no-store");
    // Tells the results page to offer Deep Search (doc 16).
    return c.json(deepEnabled(c.env) ? { ...out, deep_search: true } : out);
  };
}
