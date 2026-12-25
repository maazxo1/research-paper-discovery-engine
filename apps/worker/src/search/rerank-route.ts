/**
 * `POST /v1/search/rerank` (doc 06 §6, doc 07; plan step 3.8): the cross-encoder pass over
 * the top results of a search, after the first results are on screen.
 *
 * Body: `{ rerank_token, items: [{ doc, title, snippet }] }`. The items are the token's doc
 * ids, in its order, with the title and snippet the browser already shows (reading ~25 cards
 * here would cost more CPU than Workers Free allows, spike 08). A client that sends other
 * texts only changes its own order; the token stops it from choosing the list, forging the
 * LTR scores the blend uses, or reranking twice.
 *
 * Any failure after admission (timeout, model error) answers 200 with the LTR order and
 * `degraded: ["rerank"]`: the browser simply keeps what it shows.
 */
import { blendOrder, DEFAULT_ALPHA } from "@rpde/ranking";
import * as z from "zod/mini";
import { budget } from "../budget.js";
import { reportedNeurons } from "../embed.js";
import { ProblemError } from "../http/problem.js";
import type { Ctx } from "./common.js";
import { log } from "./common.js";
import { hmacKey, MAX_TOKEN_CHARS, verifyToken } from "./rerank-token.js";

export const RERANK_MODEL = "@cf/baai/bge-reranker-base";
export const RERANK_TIMEOUT_MS = 600;
export const MAX_ITEMS = 25;
export const MAX_TITLE = 300;
export const MAX_SNIPPET = 320;
export const MAX_BODY_BYTES = 24 * 1024;
/** Per client (IP) and minute; a normal session reranks at most once per search. */
export const RERANKS_PER_MINUTE = 30;
/** bge-reranker-base costs 283 neurons per million tokens (spike 04). */
const NEURONS_PER_TOKEN = 283 / 1e6;
/** Reserve with headroom: ~4 characters per token is an estimate. */
const RESERVE_MARGIN = 1.25;

const Body = z.strictObject({
  rerank_token: z.string().check(z.maxLength(MAX_TOKEN_CHARS)),
  items: z
    .array(
      z.strictObject({
        doc: z.int().check(z.nonnegative()),
        title: z.string().check(z.maxLength(MAX_TITLE)),
        snippet: z.string().check(z.maxLength(MAX_SNIPPET)),
      }),
    )
    .check(z.minLength(2), z.maxLength(MAX_ITEMS)),
});

/** The text the cross-encoder sees for one result. */
export const rerankText = (title: string, snippet: string): string =>
  snippet.length === 0 ? title : `${title}. ${snippet}`;

/** Neurons to reserve for one call: query paired with each text, ~4 characters a token. */
export function rerankReserve(query: string, texts: readonly string[]): number {
  let tokens = 0;
  for (const t of texts) tokens += Math.ceil((query.length + t.length) / 4) + 3;
  return tokens * NEURONS_PER_TOKEN * RESERVE_MARGIN;
}

/** Cross-encoder scores in input order, or null if the response is not one score per text. */
export function parseRerank(out: unknown, n: number): Float64Array | null {
  const rows = (out as { response?: unknown } | null)?.response;
  if (!Array.isArray(rows)) return null;
  const scores = new Float64Array(n).fill(Number.NaN);
  for (const r of rows as { id?: unknown; score?: unknown }[]) {
    if (!Number.isInteger(r.id) || typeof r.score !== "number") return null;
    const i = r.id as number;
    if (i < 0 || i >= n) return null;
    scores[i] = r.score;
  }
  return scores.every(Number.isFinite) ? scores : null;
}

async function readBody(c: Ctx): Promise<z.infer<typeof Body>> {
  const text = await c.req.text();
  if (text.length > MAX_BODY_BYTES) {
    throw new ProblemError("validation-error", `body: at most ${MAX_BODY_BYTES} bytes`);
  }
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch {
    throw new ProblemError("validation-error", "body: not JSON");
  }
  const r = Body.safeParse(json);
  if (!r.success) {
    const i = r.error.issues[0];
    throw new ProblemError(
      "validation-error",
      `body.${i?.path.join(".") || ""}: ${i?.message ?? "invalid"}`,
    );
  }
  return r.data;
}

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T | "timeout"> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const t = new Promise<"timeout">((resolve) => {
    timer = setTimeout(() => resolve("timeout"), ms);
  });
  return Promise.race([p, t]).finally(() => clearTimeout(timer));
}

export function rerankRoute() {
  return async (c: Ctx): Promise<Response> => {
    const requestId = c.get("requestId");
    c.header("cache-control", "private, no-store");
    const secret = c.env.RERANK_KEY;
    if (secret === undefined || secret === "") {
      throw new ProblemError("upstream-unavailable", "reranking is not configured");
    }
    const body = await readBody(c);
    const v = await verifyToken(await hmacKey(secret), body.rerank_token);
    if (!v.ok) {
      if (v.reason === "expired") throw new ProblemError("rerank-token-used", "token expired");
      throw new ProblemError("validation-error", "rerank_token: invalid");
    }
    const { claims } = v;
    const docs = body.items.map((i) => i.doc);
    if (docs.length !== claims.ids.length || docs.some((d, k) => d !== claims.ids[k])) {
      throw new ProblemError("validation-error", "items: not the token's results, in its order");
    }
    const ltrOrder = { order: claims.ids, ce: null, degraded: ["rerank"] };
    const texts = body.items.map((i) => rerankText(i.title, i.snippet));
    const reserve = rerankReserve(claims.q, texts);

    const stub = budget(c.env);
    const admit = await stub.admitRerank({
      subject: `rerank:${c.req.header("cf-connecting-ip") ?? "unknown"}`,
      nonce: claims.n,
      expS: claims.exp,
      neurons: reserve,
      perMinute: RERANKS_PER_MINUTE,
    });
    if (admit.status === "rate-limited") {
      c.header("retry-after", String(Math.max(1, admit.resetS - Math.floor(Date.now() / 1000))));
      throw new ProblemError("rate-limited", `at most ${RERANKS_PER_MINUTE} reranks a minute`);
    }
    if (admit.status === "reused")
      throw new ProblemError("rerank-token-used", "token already used");
    if (admit.status !== "ok") return c.json({ ...ltrOrder, degraded: ["rerank_budget"] });

    const { reservation } = admit;
    const t0 = Date.now();
    let out: unknown;
    try {
      out = await withTimeout(
        c.env.AI.run(RERANK_MODEL, {
          query: claims.q,
          contexts: texts.map((text) => ({ text })),
        } as never),
        RERANK_TIMEOUT_MS,
      );
    } catch (e) {
      log("warn", "rerank call failed", requestId, e);
      out = null;
    }
    c.header("server-timing", `rerank;dur=${Date.now() - t0}`);
    const ce = out === "timeout" ? null : parseRerank(out, texts.length);
    // A timed-out call may still run and be billed: keep the estimate.
    const neurons =
      out === "timeout" ? reserve : (reportedNeurons(out) ?? (ce === null ? 0 : reserve));
    c.executionCtx.waitUntil(stub.reconcile(reservation.bucket, reservation.day, reserve, neurons));
    if (ce === null) return c.json(ltrOrder);

    const { order } = blendOrder(ce, claims.s, DEFAULT_ALPHA);
    return c.json({
      order: order.map((k) => claims.ids[k]),
      ce: Array.from(ce, (x) => Number(x.toPrecision(6))),
      alpha: DEFAULT_ALPHA,
      neurons,
      degraded: [],
    });
  };
}
