/**
 * Adaptive rerank (doc 06 §6–7, plan step 3.8): rerank tokens issued by the rank step,
 * `POST /v1/search/rerank`, and BudgetDO's single-use nonces, rate limits and borrowing.
 * Workers AI is replaced by a fake; nothing here spends neurons.
 */
import { createExecutionContext, env, waitOnExecutionContext } from "cloudflare:test";
import { openIndex } from "@rpde/index-access";
import { plan as makePlan } from "@rpde/query-parser";
import { wireScore } from "@rpde/ranking";
import { BROWSER_BUDGET, retrieve } from "@rpde/search";
import { beforeEach, describe, expect, it } from "vitest";
import { BORROW_AFTER_UTC_HOUR, BUCKETS, budget, resetShareCache } from "../src/budget.js";
import type { Embedder } from "../src/embed.js";
import { createApp } from "../src/index.js";
import { assetSource } from "../src/index-state.js";
import { RERANK_MODEL, rerankReserve } from "../src/search/rerank-route.js";
import {
  hmacKey,
  newNonce,
  type RerankClaims,
  signToken,
  verifyToken,
} from "../src/search/rerank-token.js";

const noEmbed: Embedder = { embed: async () => ({ ok: false, reason: "budget" }) };

async function call(path: string, init: RequestInit, bindings: Env = env): Promise<Response> {
  const app = createApp({ embedder: () => noEmbed });
  const ctx = createExecutionContext();
  const res = await app.fetch(new Request(`https://rpde.test${path}`, init), bindings, ctx);
  await waitOnExecutionContext(ctx);
  return res;
}

const post = (path: string, body: unknown, bindings?: Env) =>
  call(
    path,
    {
      method: "POST",
      headers: { "content-type": "application/json", "cf-connecting-ip": "203.0.113.7" },
      body: JSON.stringify(body),
    },
    bindings,
  );

/** The browser's side: retrieve over the static files, then POST /v1/search/rank. */
async function search(q: string, qs = "", bindings?: Env, extra: Record<string, unknown> = {}) {
  const source = assetSource(env);
  const handle = await openIndex(source);
  const r = await retrieve(source, handle, makePlan(q), {
    budget: BROWSER_BUDGET,
    vector: Promise.resolve(null),
    centroids: () => Promise.reject(new Error("no vector")),
  });
  const res = await post(
    `/v1/search/rank?q=${encodeURIComponent(q)}&explain=true${qs}`,
    {
      v: handle.v,
      lex: r.lex === null ? null : [...r.lex.ids],
      lex_scores: r.lex === null ? undefined : Array.from(r.lex.scores, wireScore),
      lex_title_hits: r.lex === null ? undefined : [...r.lex.titleHits],
      dense: null,
      ...extra,
    },
    bindings,
  );
  expect(res.status).toBe(200);
  return (await res.json()) as {
    rerank_token?: string;
    rerank_docs?: number[];
    results: { doc: number }[];
    stats: { rerank: string | null };
  };
}

const QUESTION = "how do language models learn from very long documents";

/** Fake Workers AI: scores each context by `score(text)`, or behaves badly. */
function withAi(behaviour: "ok" | "slow" | "garbage", calls: unknown[] = []): Env {
  return {
    ...env,
    AI: {
      run: async (model: string, input: { query: string; contexts: { text: string }[] }) => {
        calls.push({ model, input });
        if (behaviour === "slow") await new Promise((r) => setTimeout(r, 2000));
        if (behaviour === "garbage") return { response: [{ id: 0 }] };
        // Prefers later items: the reverse of the LTR order.
        return {
          response: input.contexts.map((_, id) => ({ id, score: id / input.contexts.length })),
          usage: { neurons: 0.5 },
        };
      },
    } as unknown as Ai,
  };
}

/** Items for a token, as the browser would send them (title + snippet it shows). */
function itemsFor(token: string) {
  const claims = JSON.parse(
    atob((token.split(".")[1] as string).replaceAll("-", "+").replaceAll("_", "/")),
  ) as RerankClaims;
  return {
    claims,
    items: claims.ids.map((doc) => ({ doc, title: `Paper ${doc}`, snippet: "A snippet." })),
  };
}

beforeEach(() => resetShareCache());

describe("rerank tokens", () => {
  const claims = (over: Partial<RerankClaims> = {}): RerankClaims => ({
    q: "q",
    ids: [1, 2],
    s: [0.5, 0.25],
    v: 1,
    exp: 2_000_000_000,
    n: newNonce(),
    ...over,
  });

  it("verifies what it signed and nothing else", async () => {
    const key = await hmacKey("k1");
    const c = claims();
    const t = await signToken(key, c);
    expect(await verifyToken(key, t, 1_900_000_000)).toEqual({ ok: true, claims: c });
    // Another key, a changed payload, a changed signature, junk.
    expect((await verifyToken(await hmacKey("k2"), t)).ok).toBe(false);
    const [v, body, mac] = t.split(".") as [string, string, string];
    const forged = btoa(JSON.stringify({ ...c, ids: [2, 1] }))
      .replaceAll("+", "-")
      .replaceAll("/", "_")
      .replace(/=+$/, "");
    expect(await verifyToken(key, `${v}.${forged}.${mac}`)).toEqual({
      ok: false,
      reason: "signature",
    });
    expect((await verifyToken(key, `${v}.${body}.${mac.slice(0, -2)}AA`)).ok).toBe(false);
    for (const junk of ["", "v1", "v2.a.b", "v1.!!.b", "v1.a.b.c"]) {
      expect((await verifyToken(key, junk)).ok).toBe(false);
    }
  });

  it("refuses an expired token", async () => {
    const key = await hmacKey("k1");
    const t = await signToken(key, claims({ exp: 100 }));
    expect(await verifyToken(key, t, 101)).toEqual({ ok: false, reason: "expired" });
  });

  it("estimates a call's neurons from its text (283 per million tokens)", () => {
    const texts = Array.from({ length: 25 }, () => "x".repeat(300));
    const n = rerankReserve("q".repeat(60), texts);
    expect(n).toBeGreaterThan(0.6);
    expect(n).toBeLessThan(1.5);
  });
});

describe("the rank step issues rerank tokens", () => {
  it("for a natural-language question with budget left", async () => {
    const body = await search(QUESTION);
    expect(body.stats.rerank).toBe("rerank");
    expect(body.rerank_token).toMatch(/^v1\./);
    const { claims } = itemsFor(body.rerank_token as string);
    expect(claims.q).toBe(QUESTION);
    // The token covers the first page's papers, named in rerank_docs.
    expect(claims.ids).toEqual(body.results.map((r) => r.doc));
    expect(body.rerank_docs).toEqual(claims.ids);
  });

  it("not in quick mode, not past page 1, not without the secret", async () => {
    expect((await search(QUESTION, "&mode=quick")).rerank_token).toBeUndefined();
    expect((await search(QUESTION, "&page=2")).rerank_token).toBeUndefined();
    // The early keyword-only answer is replaced moments later: no token to waste on it.
    const early = await search(QUESTION, "", undefined, { degraded: ["dense_pending"] });
    expect(early.rerank_token).toBeUndefined();
    const { RERANK_KEY: _k, ...noKey } = env;
    expect((await search(QUESTION, "", noKey as Env)).rerank_token).toBeUndefined();
  });
});

describe("POST /v1/search/rerank", () => {
  it("blends the cross-encoder with the LTR scores and answers the new order", async () => {
    const { rerank_token } = await search(QUESTION);
    const { claims, items } = itemsFor(rerank_token as string);
    const calls: { model: string; input: { query: string; contexts: unknown[] } }[] = [];
    const res = await post("/v1/search/rerank", { rerank_token, items }, withAi("ok", calls));
    expect(res.status).toBe(200);
    const body = (await res.json()) as { order: number[]; ce: number[]; degraded: string[] };
    expect(body.degraded).toEqual([]);
    expect(body.ce).toHaveLength(items.length);
    expect([...body.order].sort((a, b) => a - b)).toEqual([...claims.ids].sort((a, b) => a - b));
    expect(body.order).not.toEqual(claims.ids); // the fake prefers the LTR order's tail
    expect(calls).toHaveLength(1);
    expect(calls[0]?.model).toBe(RERANK_MODEL);
    expect(calls[0]?.input.query).toBe(QUESTION);
    expect(calls[0]?.input.contexts).toHaveLength(items.length);
  });

  it("reranks a token once", async () => {
    const { rerank_token } = await search(QUESTION);
    const { items } = itemsFor(rerank_token as string);
    expect((await post("/v1/search/rerank", { rerank_token, items }, withAi("ok"))).status).toBe(
      200,
    );
    const again = await post("/v1/search/rerank", { rerank_token, items }, withAi("ok"));
    expect(again.status).toBe(409);
    expect(again.headers.get("content-type")).toBe("application/problem+json");
  });

  it("refuses other items, a reordered list and tampered tokens without calling the model", async () => {
    const { rerank_token } = await search(QUESTION);
    const { items } = itemsFor(rerank_token as string);
    const calls: unknown[] = [];
    const ai = withAi("ok", calls);
    const cases: [string, unknown][] = [
      ["reordered", { rerank_token, items: [...items].reverse() }],
      ["other doc", { rerank_token, items: [{ ...items[0], doc: 99_999 }, ...items.slice(1)] }],
      ["too few", { rerank_token, items: items.slice(0, 1) }],
      ["long title", { rerank_token, items: [{ ...items[0], title: "x".repeat(301) }] }],
      ["tampered", { rerank_token: `${rerank_token}x`, items }],
      ["extra key", { rerank_token, items, alpha: 1 }],
    ];
    for (const [name, body] of cases) {
      const res = await post("/v1/search/rerank", body, ai);
      expect(res.status, name).toBe(400);
    }
    expect(calls).toHaveLength(0);
  });

  it("keeps the LTR order when the model is slow or answers nonsense", async () => {
    for (const how of ["slow", "garbage"] as const) {
      const { rerank_token } = await search(QUESTION);
      const { claims, items } = itemsFor(rerank_token as string);
      const res = await post("/v1/search/rerank", { rerank_token, items }, withAi(how));
      expect(res.status, how).toBe(200);
      expect(await res.json(), how).toMatchObject({
        order: claims.ids,
        ce: null,
        degraded: ["rerank"],
      });
    }
  });

  it("is unavailable, not broken, without the secret", async () => {
    const { RERANK_KEY: _k, ...noKey } = env;
    const res = await post(
      "/v1/search/rerank",
      { rerank_token: "v1.a.b", items: [] },
      noKey as Env,
    );
    expect(res.status).toBe(503);
  });
});

describe("BudgetDO: nonces, rate limits, borrowing, purge", () => {
  // Nonces and counters use dates in the far future: one that expires in the real past sets an
  // overdue alarm, which could purge it while the test is still counting.
  it("claims a nonce once, and never after it expired", async () => {
    const stub = budget(env);
    const T = Date.UTC(2099, 0, 2, 12);
    const exp = Math.floor(T / 1000) + 120;
    expect(await stub.claim("n1", exp, T)).toBe(true);
    expect(await stub.claim("n1", exp, T)).toBe(false);
    expect(await stub.claim("n2", exp, (exp + 1) * 1000)).toBe(false);
  });

  it("counts events per fixed window", async () => {
    const stub = budget(env);
    const T = Date.UTC(2099, 0, 3, 12);
    for (let i = 1; i <= 3; i++) expect((await stub.rate("ip:a", 60, 3, T)).ok).toBe(true);
    const over = await stub.rate("ip:a", 60, 3, T);
    expect(over).toMatchObject({ ok: false, count: 4 });
    expect((await stub.rate("ip:b", 60, 3, T)).ok).toBe(true); // per subject
    expect((await stub.rate("ip:a", 60, 3, over.resetS * 1000)).count).toBe(1); // next window
  });

  it("lets rerank borrow from reserve only after 18:00 UTC", async () => {
    const stub = budget(env);
    const T = Date.UTC(2026, 0, 4, 12);
    const evening = Date.UTC(2026, 0, 4, BORROW_AFTER_UTC_HOUR, 30);
    await stub.reserve("rerank", BUCKETS.rerank, T);
    expect((await stub.reserve("rerank", 1, T)).ok).toBe(false);
    const borrowed = await stub.reserve("rerank", 1, evening);
    expect(borrowed).toMatchObject({ ok: true, bucket: "reserve" });
    // A spent embed_query borrows from rerank only (spent here), never from reserve.
    await stub.reserve("embed_query", BUCKETS.embed_query, evening);
    expect((await stub.reserve("embed_query", 1, evening)).ok).toBe(false);
    expect((await stub.snapshot(evening)).reserve.used).toBe(1);
  });

  it("lets query embeddings borrow unspent rerank neurons, so rerank degrades first", async () => {
    const stub = budget(env);
    const T = Date.UTC(2026, 0, 6, 9);
    await stub.reserve("embed_query", BUCKETS.embed_query, T);
    const lent = await stub.reserve("embed_query", 2, T);
    expect(lent).toMatchObject({ ok: true, bucket: "rerank", used: 2 });
    await stub.reconcile(lent.bucket, lent.day, 2, 1.5);
    const snap = await stub.snapshot(T);
    expect(snap.embed_query.used).toBe(BUCKETS.embed_query);
    expect(snap.rerank.used).toBe(1.5);
    // embed_delta neither lends nor borrows.
    await stub.reserve("embed_delta", BUCKETS.embed_delta, T);
    expect((await stub.reserve("embed_delta", 1, T)).ok).toBe(false);
    expect((await stub.snapshot(T)).rerank.used).toBe(1.5);
  });

  it("purges expired nonces and counters", async () => {
    const stub = budget(env);
    // A clock ahead of the real one: rows that expire in the real past would set an overdue
    // alarm, which could fire and purge them while this test counts.
    const T = Date.now() + 86_400_000;
    const s = Math.floor(T / 1000);
    const base = await stub.purge(T);
    await stub.claim("old", s + 10, T);
    await stub.claim("new", s + 1000, T);
    await stub.rate("ip:z", 60, 5, T);
    expect(await stub.purge((s + 100) * 1000)).toEqual({
      nonces: base.nonces + 1,
      rates: base.rates,
    });
    expect(await stub.claim("new", s + 1000, (s + 100) * 1000)).toBe(false); // still claimed
    expect(await stub.purge((s + 2000) * 1000)).toEqual(base);
  });
});

/** Spends what is left today of `rerank` and of the `reserve` it may borrow after 18:00 UTC. */
async function spendTodaysRerankBudget(): Promise<void> {
  const stub = budget(env);
  const now = Date.now();
  const snap = await stub.snapshot(now);
  for (const b of ["rerank", "reserve"] as const) {
    const left = snap[b].cap - snap[b].used;
    if (left > 0) expect((await stub.reserve(b, left, now)).ok).toBe(true);
  }
}

// Last: these spend today's real rerank budget, which the tests above need (Durable Object
// storage is shared by the tests of a file).
describe("when the rerank budget is spent", () => {
  it("answers the LTR order, spending nothing, when the bucket is empty", async () => {
    const { rerank_token } = await search(QUESTION);
    const { claims, items } = itemsFor(rerank_token as string);
    await spendTodaysRerankBudget();
    const calls: unknown[] = [];
    const res = await post("/v1/search/rerank", { rerank_token, items }, withAi("ok", calls));
    expect(await res.json()).toMatchObject({ order: claims.ids, degraded: ["rerank_budget"] });
    expect(calls).toHaveLength(0);
  });

  it("the rank step issues no token", async () => {
    // Spent by the test above (rerank, and reserve in case it is after 18:00 UTC).
    const body = await search(QUESTION);
    expect(body.stats.rerank).toBe("skip-budget");
    expect(body.rerank_token).toBeUndefined();
  });
});
