import { createExecutionContext, env } from "cloudflare:test";
import { beforeEach, describe, expect, it } from "vitest";
import { BUCKETS, budget } from "../src/budget.js";
import { clearEmbedMemory, EMBED_DIM, workersAiEmbedder } from "../src/embed.js";
import { API_SECURITY_HEADERS, requestCost } from "../src/http/protect.js";
import { createApp } from "../src/index.js";

const app = createApp();
/** A limiter that allows `limit` units per key, and remembers what it was asked. */
function limiter(limit: number) {
  const used = new Map<string, number>();
  return {
    used,
    limit: async ({ key, delta = 1 }: RateLimitOptions) => {
      const before = used.get(key) ?? 0;
      used.set(key, before + delta);
      return { success: before < limit };
    },
  };
}
const get = (path: string, headers: Record<string, string>, over: Partial<Env> = {}) =>
  app.fetch(
    new Request(`https://rpde.test${path}`, { headers }),
    { ...env, ...over } as Env,
    createExecutionContext(),
  );

describe("requests per visitor", () => {
  it("answers 429 with retry-after once a visitor is over, and only for them", async () => {
    const RATE_LIMIT = limiter(2);
    const a = { "cf-connecting-ip": "203.0.113.1" };
    expect((await get("/v1/health", a, { RATE_LIMIT })).status).toBe(200);
    expect((await get("/v1/health", a, { RATE_LIMIT })).status).toBe(200);
    const over = await get("/v1/health", a, { RATE_LIMIT });
    expect(over.status).toBe(429);
    const wait = Number(over.headers.get("retry-after"));
    expect(wait).toBeGreaterThan(50);
    expect(wait).toBeLessThanOrEqual(60);
    expect(await over.json()).toMatchObject({ type: "https://rpde.dev/problems/rate-limited" });
    const other = await get("/v1/health", { "cf-connecting-ip": "203.0.113.2" }, { RATE_LIMIT });
    expect(other.status).toBe(200);
  });

  it("counts an IPv6 network as one visitor, and heavy endpoints for more", async () => {
    const RATE_LIMIT = limiter(100);
    await get("/v1/health", { "cf-connecting-ip": "2001:db8:0:1::1" }, { RATE_LIMIT });
    await get("/v1/papers/W0", { "cf-connecting-ip": "2001:db8:0:1::2" }, { RATE_LIMIT });
    expect([...RATE_LIMIT.used]).toEqual([["2001:db8:0:1::/64", 6]]);
    expect(requestCost("/v1/papers/W1")).toBe(5);
    expect(requestCost("/v1/search/rank")).toBe(1);
  });

  it("uses the binding from wrangler.jsonc", async () => {
    const key = "protect-test";
    expect((await env.RATE_LIMIT.limit({ key, delta: 300 })).success).toBe(true);
    expect((await env.RATE_LIMIT.limit({ key })).success).toBe(false);
  });

  it("lets requests through when the limiter fails", async () => {
    const RATE_LIMIT = {
      limit: async () => {
        throw new Error("down");
      },
    };
    const res = await get("/v1/health", { "cf-connecting-ip": "203.0.113.3" }, { RATE_LIMIT });
    expect(res.status).toBe(200);
  });

  it("refuses other sites' pages where neurons are spent, but not elsewhere", async () => {
    const cross = { "sec-fetch-site": "cross-site" };
    expect((await get("/v1/search/embed?q=x", cross)).status).toBe(403);
    expect((await get("/v1/health", cross)).status).toBe(200);
    expect((await get("/v1/search/embed", { "sec-fetch-site": "same-origin" })).status).toBe(400);
  });
});

it("sets the security headers on answers and on errors", async () => {
  for (const path of ["/v1/health", "/v1/nope", "/v1/search"]) {
    const res = await get(path, {});
    for (const [name, value] of Object.entries(API_SECURITY_HEADERS)) {
      expect(res.headers.get(name), `${path} ${name}`).toBe(value);
    }
  }
});

describe("each visitor's daily share", () => {
  const T = Date.UTC(2099, 2, 1, 12);
  beforeEach(clearEmbedMemory);

  it("stops one visitor's embeddings and leaves the budget to the others", async () => {
    const stub = budget(env);
    const ask = (who: string) =>
      stub.admitEmbed({ neurons: 1, visitor: { subject: `embed:${who}`, perDay: 2 } }, T);
    expect(await ask("a")).toMatchObject({ ok: true, bucket: "embed_query" });
    expect(await ask("a")).not.toBeNull();
    expect(await ask("a")).toBeNull();
    expect((await stub.snapshot(T)).embed_query.used).toBe(2);
    expect(await ask("b")).not.toBeNull();
  });

  it("stops one visitor's reranks without an error", async () => {
    const stub = budget(env);
    const ask = (subject: string, nonce: string) =>
      stub.admitRerank(
        { subject, nonce, expS: T / 1000 + 60, neurons: 1, perMinute: 9, perDay: 1 },
        T,
      );
    expect((await ask("rerank:a", "p1")).status).toBe("ok");
    expect((await ask("rerank:a", "p2")).status).toBe("budget");
    expect((await ask("rerank:b", "p3")).status).toBe("ok");
    expect((await stub.snapshot(T)).rerank.used).toBe(2);
    expect(BUCKETS.rerank).toBeGreaterThan(2);
  });

  it("does not count refused requests, so a flood costs no writes", async () => {
    const stub = budget(env);
    for (let i = 0; i < 5; i++) await stub.rate("flood", 60, 1, T);
    expect(await stub.rate("flood", 60, 1, T)).toMatchObject({ ok: false, count: 2 });
  });

  it("answers by keywords when the budget cannot be asked", async () => {
    const broken = {
      ...env,
      BUDGET: {
        idFromName: () => "x",
        get: () => ({
          admitEmbed: async () => {
            throw new Error("over the daily limit");
          },
        }),
      },
      AI: { run: async () => ({ data: [new Array(EMBED_DIM).fill(0)] }) },
    } as unknown as Env;
    const r = await workersAiEmbedder(broken).embed("no budget", createExecutionContext(), "v");
    expect(r).toEqual({ ok: false, reason: "error" });
  });
});
