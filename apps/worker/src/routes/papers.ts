/**
 * `GET /v1/papers/{key}` (doc 07 §4): the paper page data as JSON, for third-party API
 * consumers. The SPA reads the same static files itself and does not call this.
 *
 * Keys may contain slashes (DOIs), so the route takes the rest of the path. Reads go through
 * a budget, so a paper with many scattered neighbours degrades (`partial: true`) instead of
 * using too much CPU. Delta papers (D1) are added with the freshness pipeline (Phase 4).
 */
import {
  BudgetedSource,
  IndexUnavailableError,
  PaperReader,
  type ReadLimits,
} from "@rpde/index-access";
import type { Context } from "hono";
import { ProblemError } from "../http/problem.js";
import { getIndex } from "../index-state.js";

/** idmap + card + doc + graph, plus up to 6 neighbour card blocks. */
export const PAPER_READ_LIMITS: ReadLimits = { maxReads: 10, maxBytes: 3 * 1024 * 1024 };
const MAX_NEIGHBOURS = 25;

export async function getPaper(c: Context<{ Bindings: Env }>): Promise<Response> {
  const raw = c.req.path.replace(/^\/v1\/papers\//, "");
  let key: string;
  try {
    key = decodeURIComponent(raw);
  } catch {
    throw new ProblemError("validation-error", "the paper key is not valid URL encoding");
  }
  if (key.length === 0 || key.length > 256) {
    throw new ProblemError("validation-error", "the paper key must be 1–256 characters");
  }
  const n = Number(c.req.query("neighbours") ?? "10");
  if (!Number.isInteger(n) || n < 0 || n > MAX_NEIGHBOURS) {
    throw new ProblemError("validation-error", `neighbours must be an integer 0–${MAX_NEIGHBOURS}`);
  }

  let idx: Awaited<ReturnType<typeof getIndex>>;
  try {
    idx = await getIndex(c.env);
  } catch (e) {
    if (e instanceof IndexUnavailableError) throw new ProblemError("index-unavailable", e.message);
    throw e;
  }
  // Request-scoped reader: the read budget is per request, so its block cache is too.
  const source = new BudgetedSource(idx.source, PAPER_READ_LIMITS);
  const t0 = Date.now();
  const paper = await new PaperReader(idx.handle, source).paper(key, { neighbours: n });
  if (paper === null) throw new ProblemError("not-found", `no paper with key ${key}`);

  c.header("x-index-version", String(idx.handle.v));
  c.header("server-timing", `idx;dur=${Date.now() - t0};desc="${source.reads} reads"`);
  c.header("cache-control", "public, max-age=3600");
  return c.json({ index_version: idx.handle.v, paper });
}
