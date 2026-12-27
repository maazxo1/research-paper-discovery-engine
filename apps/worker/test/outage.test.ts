/**
 * Failure drill (doc 09 §7): each service the Worker leans on is down in turn, then all at once.
 * A visitor must still get results, and the answer must say what is missing.
 */
import { createExecutionContext, env, waitOnExecutionContext } from "cloudflare:test";
import { openIndex } from "@rpde/index-access";
import { plan } from "@rpde/query-parser";
import { wireScore } from "@rpde/ranking";
import { BROWSER_BUDGET, retrieve } from "@rpde/search";
import { beforeEach, describe, expect, it } from "vitest";
import { clearEmbedMemory, EMBED_DIM } from "../src/embed.js";
import { createApp } from "../src/index.js";
import { assetSource, resetIndexState } from "../src/index-state.js";
import { resetDeltaCount } from "../src/search/delta.js";

const down = (): never => {
  throw new Error("down");
};
const late = () => Promise.reject(new Error("down"));
const stmt = { bind: () => stmt, first: late, all: late, run: late, raw: late };
const DB = { prepare: () => stmt, batch: late, exec: late } as unknown as D1Database;
const AI = { run: late } as unknown as Ai;
/** A Durable Object that cannot be reached: every call to its stub fails. */
const BUDGET = {
  idFromName: () => ({}),
  getByName: () => new Proxy({}, { get: () => late }),
  get: () => new Proxy({}, { get: () => late }),
} as unknown as typeof env.BUDGET;
const RATE_LIMIT = { limit: late } as unknown as typeof env.RATE_LIMIT;

/** Workers AI as it answers a query, so one outage is tested at a time. */
const working = {
  run: async () => ({ data: [Array.from({ length: EMBED_DIM }, (_, i) => (i === 0 ? 1 : 0))] }),
} as unknown as Ai;
const base = { ...env, AI: working, DELTA_SEARCH_ENABLED: "1" } as unknown as typeof env;
const OUTAGES: Record<string, typeof env> = {
  "Workers AI": { ...base, AI },
  D1: { ...base, DB },
  "the budget object": { ...base, BUDGET },
  "the rate limiter": { ...base, RATE_LIMIT },
  "all four": { ...base, AI, DB, BUDGET, RATE_LIMIT },
};

async function call(path: string, bindings: typeof env, init: RequestInit = {}) {
  const ctx = createExecutionContext();
  const res = await createApp().fetch(new Request(`https://rpde.test${path}`, init), bindings, ctx);
  await waitOnExecutionContext(ctx);
  return res;
}

beforeEach(() => {
  resetDeltaCount();
  clearEmbedMemory();
  resetIndexState();
});

describe.each(Object.entries(OUTAGES))("with %s down", (_, bindings) => {
  const { key, title } = env.TEST_FIXTURE.paper42;
  const qs = `q=${encodeURIComponent(title)}`;

  it("the browser's search still finds the paper", async () => {
    const embedded = await call(`/v1/search/embed?${qs}`, bindings);
    expect(embedded.status).toBe(200);

    const source = assetSource(env);
    const handle = await openIndex(source);
    const r = await retrieve(source, handle, plan(title), {
      budget: BROWSER_BUDGET,
      vector: Promise.resolve(null),
      centroids: down,
    });
    const ranked = await call(`/v1/search/rank?${qs}`, bindings, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        v: handle.v,
        lex: [...(r.lex?.ids ?? [])],
        lex_scores: Array.from(r.lex?.scores ?? [], wireScore),
        lex_title_hits: [...(r.lex?.titleHits ?? [])],
        dense: null,
        df: Object.fromEntries(r.lex?.df ?? []),
        degraded: r.degraded,
        partial: r.partial,
        reads: r.reads,
        bytes: r.bytes,
      }),
    });
    expect(ranked.status).toBe(200);
    const body = (await ranked.json()) as { results: { doc: number }[] };
    expect(body.results.map((r) => r.doc)).toContain(r.lex?.ids[0]);
  });

  it("the server's search and the paper page still answer", async () => {
    const res = await call(`/v1/search?${qs}`, bindings);
    expect(res.status).toBe(200);
    const body = (await res.json()) as { results: unknown[] };
    expect(body.results.length).toBeGreaterThan(0);
    expect((await call(`/v1/papers/${key}`, bindings)).status).toBe(200);
    const health = await call("/v1/health", bindings);
    expect(health.status).toBe(200);
    expect(await health.json()).toMatchObject({
      status: bindings.DB === DB ? "degraded" : "ok",
    });
  });
});
