/**
 * Every public route against input nobody should send (doc 13 §8): whatever comes in, the answer
 * is a handled response, never a 500, and no model is called for a bad body.
 */
import { createExecutionContext, env, waitOnExecutionContext } from "cloudflare:test";
import { describe, expect, it, vi } from "vitest";
import { createApp } from "../src/index.js";

const run = vi.fn(async () => {
  throw new Error("no model may be called");
});
const bindings = {
  ...env,
  DEEP_ENABLED: "1",
  RATE_LIMIT: { limit: async () => ({ success: true }) },
  AI: { run } as unknown as Ai,
} as Env;

async function send(path: string, init?: RequestInit): Promise<Response> {
  const ctx = createExecutionContext();
  const res = await createApp().fetch(new Request(`https://rpde.test${path}`, init), bindings, ctx);
  await waitOnExecutionContext(ctx);
  return res;
}
const post = (path: string, body: BodyInit) => send(path, { method: "POST", body });

const HOSTILE = [
  "",
  " ",
  "\u0000",
  "'; DROP TABLE delta_papers; --",
  '" OR 1=1 --',
  'title:("a" AND',
  "((((((((((((((((",
  "<script>alert(1)</script>",
  "../../../../etc/passwd",
  "%00%0d%0aset-cookie:a=b",
  "\ud800",
  "\u202e\u200b\u0301".repeat(40),
  "a".repeat(5000),
  "NEAR(a b, 999999)",
  "{}[]*:^~-+",
  "year:9999999999999999999999",
];

const JSON_ROUTES = [
  "/v1/search/rank?q=graph",
  "/v1/search/rerank",
  "/v1/deep/plan",
  "/v1/deep/grade",
  "/v1/deep/explain",
];
const BODIES = [
  "",
  "null",
  "[]",
  "0",
  '"text"',
  "{",
  "{}",
  '{"__proto__":{"admin":true}}',
  '{"v":1e999,"lex":[-1],"dense":[1.5]}',
  '{"question":{"toString":"x"}}',
  '{"run_token":"a.b.c","papers":[{"title":"t","abstract":"a"}]}',
  `{"run_token":"${"x".repeat(9000)}","titles":["a"]}`,
  `${"[".repeat(20000)}${"]".repeat(20000)}`,
];

describe("hostile input", () => {
  it("in search text and paper keys gets a handled answer", async () => {
    for (const text of HOSTILE) {
      const q = encodeURIComponent(text.replace(/[\ud800-\udfff]/g, "\ufffd"));
      for (const path of [`/v1/search?mode=quick&q=${q}`, `/v1/papers/${q}`]) {
        const res = await send(path);
        expect(res.status, path.slice(0, 80)).toBeLessThan(500);
        expect(res.headers.get("content-type")).toMatch(/json/);
        expect(res.headers.get("set-cookie")).toBeNull();
        expect(res.headers.get("x-content-type-options")).toBe("nosniff");
        await res.arrayBuffer();
      }
    }
  });

  it("in filters gets a 400, or is a value we accept", async () => {
    for (const query of [
      "year_min=abc",
      "year_min=-1&year_max=99999999",
      "field=1;DELETE",
      "sort=__proto__",
      "page=1e9",
      "size=-5",
      "mode=constructor",
      "min_citations=NaN",
    ]) {
      const res = await send(`/v1/search?q=graph&${query}`);
      expect(res.status, query).toBe(400);
      expect(await res.json()).toMatchObject({ title: "Invalid request" });
    }
  });

  it("in bodies gets a client error without a model call or a stack trace", async () => {
    run.mockClear();
    for (const path of JSON_ROUTES) {
      for (const body of BODIES) {
        const res = await post(path, body);
        const text = await res.text();
        expect(res.status, `${path} ${body.slice(0, 40)}`).toBeGreaterThanOrEqual(400);
        expect(res.status, `${path} ${body.slice(0, 40)}`).toBeLessThan(500);
        expect(text).not.toMatch(/\bat \w+.*:\d+:\d+|\.ts\b/);
      }
    }
    expect(run).not.toHaveBeenCalled();
  });

  it("that never ends is cut off early", async () => {
    let sent = 0;
    let cancelled = false;
    const endless = new ReadableStream<Uint8Array>({
      pull(c) {
        sent += 65_536;
        c.enqueue(new Uint8Array(65_536).fill(32));
      },
      cancel() {
        cancelled = true;
      },
    });
    const res = await send("/v1/deep/plan", { method: "POST", body: endless });
    expect(res.status).toBe(400);
    expect(sent).toBeLessThan(1_000_000);
    expect(cancelled).toBe(true);
    await res.arrayBuffer();
  });

  it("with the wrong method or path is a 404, not a crash", async () => {
    for (const [method, path] of [
      ["DELETE", "/v1/search?q=a"],
      ["POST", "/v1/health"],
      ["GET", "/v1/deep/plan"],
      ["GET", "/v1/admin/../admin/status"],
      ["PUT", "/v1/unknown"],
    ] as const) {
      const res = await send(path, { method });
      expect([400, 401, 404, 405], `${method} ${path}`).toContain(res.status);
      await res.arrayBuffer();
    }
  });
});
