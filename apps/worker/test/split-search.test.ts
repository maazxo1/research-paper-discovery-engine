/**
 * The web app's split search (ADR-031): `GET /v1/search/embed` and `POST /v1/search/rank`,
 * driven the way the browser drives them (retrieval with `@rpde/search` over the same static
 * files, then the rank call).
 */
import { createExecutionContext, env, waitOnExecutionContext } from "cloudflare:test";
import { decodeVectorB64 } from "@rpde/codecs";
import { openIndex } from "@rpde/index-access";
import { plan as makePlan } from "@rpde/query-parser";
import { wireScore } from "@rpde/ranking";
import { BROWSER_BUDGET, BROWSER_FILTERED_BUDGET, retrieve } from "@rpde/search";
import { beforeEach, describe, expect, it } from "vitest";
import { clearEmbedMemory, EMBED_DIM, type Embedder } from "../src/embed.js";
import { EMBED_MODEL, QUERY_INSTRUCTION } from "../src/embedder.js";
import { createApp } from "../src/index.js";
import { assetSource, resetIndexState } from "../src/index-state.js";
import { resetDeltaCount } from "../src/search/delta.js";
import { MAX_BODY_BYTES } from "../src/search/rank-route.js";

const P42 = env.TEST_FIXTURE.paper42;
const unit = (): Float32Array => {
  const v = new Float32Array(EMBED_DIM);
  v[0] = 1;
  return v;
};
const working: Embedder = {
  embed: async () => ({ ok: true, vector: unit(), source: "ai", neurons: 0.03 }),
};
const exhausted: Embedder = { embed: async () => ({ ok: false, reason: "budget" }) };

async function call(
  path: string,
  init: RequestInit = {},
  embedder: Embedder = working,
  bindings: typeof env = env,
): Promise<Response> {
  const app = createApp({ embedder: () => embedder });
  const ctx = createExecutionContext();
  const res = await app.fetch(new Request(`https://rpde.test${path}`, init), bindings, ctx);
  await waitOnExecutionContext(ctx);
  return res;
}

const rank = (qs: string, body: unknown): Promise<Response> =>
  call(`/v1/search/rank?${qs}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });

/** What the browser does before calling rank: retrieve over the static files. */
async function browserCandidates(q: string, filtered = false) {
  const source = assetSource(env);
  const handle = await openIndex(source);
  const r = await retrieve(source, handle, makePlan(q), {
    budget: filtered ? BROWSER_FILTERED_BUDGET : BROWSER_BUDGET,
    vector: Promise.resolve(null),
    centroids: () => Promise.reject(new Error("no vector, no centroids")),
  });
  return {
    v: handle.v,
    lex: r.lex === null ? null : [...r.lex.ids],
    lex_scores: r.lex === null ? undefined : Array.from(r.lex.scores, wireScore),
    lex_title_hits: r.lex === null ? undefined : [...r.lex.titleHits],
    dense: null,
    df: Object.fromEntries(r.lex?.df ?? []),
    degraded: r.degraded,
    partial: r.partial,
    reads: r.reads,
    bytes: r.bytes,
  };
}

/** The test bindings, with an index manifest that records a different embedding model. */
function withForeignModel(): typeof env {
  const assets = env.ASSETS;
  return {
    ...env,
    ASSETS: {
      ...assets,
      fetch: async (input: RequestInfo | URL, init?: RequestInit) => {
        const res = await assets.fetch(input, init);
        if (
          !new URL(input instanceof Request ? input.url : String(input)).pathname.endsWith(
            "/idx/manifest.json",
          )
        ) {
          return res;
        }
        const m = (await res.json()) as { vector: { model: string } };
        m.vector.model = "other/model";
        return Response.json(m);
      },
    } as typeof assets,
  };
}

beforeEach(() => {
  resetDeltaCount();
  clearEmbedMemory();
  resetIndexState();
});

describe("GET /v1/search/embed", () => {
  it("returns the query vector as float16 base64 with its vector space", async () => {
    const res = await call(`/v1/search/embed?q=${encodeURIComponent(P42.title)}`);
    expect(res.status).toBe(200);
    expect(res.headers.get("cache-control")).toBe("private, max-age=86400");
    const body = (await res.json()) as Record<string, unknown>;
    expect(body).toMatchObject({
      model: EMBED_MODEL,
      dim: EMBED_DIM,
      query_instruction: QUERY_INSTRUCTION,
      degraded: [],
    });
    const v = decodeVectorB64(body.vector as string, EMBED_DIM);
    expect(v[0]).toBe(1);
    expect(v[1]).toBe(0);
  });

  it("answers vector: null with a reason when the budget is spent (not cached)", async () => {
    const res = await call("/v1/search/embed?q=transformers", {}, exhausted);
    expect(res.status).toBe(200);
    expect(res.headers.get("cache-control")).toBe("no-store");
    expect(await res.json()).toMatchObject({ vector: null, degraded: ["dense_budget"] });
  });

  it("spends no neurons when the deployed index uses another embedder (ADR-030)", async () => {
    let calls = 0;
    const counting: Embedder = {
      embed: async (...args) => {
        calls++;
        return working.embed(...args);
      },
    };
    const res = await call("/v1/search/embed?q=transformers", {}, counting, withForeignModel());
    expect(res.status).toBe(200);
    expect(res.headers.get("cache-control")).toBe("no-store");
    expect(await res.json()).toMatchObject({ vector: null, degraded: ["dense"] });
    expect(calls).toBe(0);
  });

  it("validates q", async () => {
    for (const qs of ["", "q=", `q=${"x".repeat(501)}`]) {
      const res = await call(`/v1/search/embed?${qs}`);
      expect(res.status, qs).toBe(400);
      expect(res.headers.get("content-type")).toBe("application/problem+json");
    }
  });
});

describe("POST /v1/search/rank", () => {
  it("ranks browser-retrieved candidates: the paper is found by its title", async () => {
    const q = P42.title;
    const cand = await browserCandidates(q);
    const res = await rank(`q=${encodeURIComponent(q)}&mode=quick&explain=true`, cand);
    expect(res.status).toBe(200);
    expect(res.headers.get("cache-control")).toBe("private, no-store");
    const body = (await res.json()) as {
      results: { doc: number; explain: { lex_rank: number | null } }[];
      query: { terms: string[] };
      stats: { retrieval: string; reads: number };
    };
    expect(body.results.slice(0, 3).map((r) => r.doc)).toContain(P42.doc);
    expect(body.query.terms.length).toBeGreaterThan(0);
    expect(body.stats).toMatchObject({ retrieval: "browser", reads: cand.reads });
  });

  it("applies filters to the over-fetched candidates", async () => {
    const q = "language models";
    const cand = await browserCandidates(q, true);
    const res = await rank(`q=${encodeURIComponent(q)}&mode=quick&year_min=2020`, cand);
    const body = (await res.json()) as { results: { doc: number }[] };
    expect(body.results.length).toBeGreaterThan(0);
    // The fixture's year is 2015 + doc % 11.
    for (const r of body.results) expect(2015 + (r.doc % 11)).toBeGreaterThanOrEqual(2020);
  });

  it("a new isolate filters, counts and excludes as completely as a warm one", async () => {
    const q = "language models";
    const cand = await browserCandidates(q, true);
    const ask = async () =>
      (await (
        await rank(`q=${encodeURIComponent(q)}&year_min=2018&oa=true&size=50`, cand)
      ).json()) as { results: unknown[]; facets: unknown; degraded: string[] };
    resetIndexState();
    const first = await ask();
    const second = await ask();
    expect(first.results.length).toBeGreaterThan(0);
    expect(first.degraded).toEqual(second.degraded);
    expect(first.results).toEqual(second.results);
    expect(first.facets).toEqual(second.facets);
  });

  it("says so when the paper features cannot be read, and recovers", async () => {
    const q = "language models";
    const cand = await browserCandidates(q);
    const broken = {
      ...env,
      ASSETS: {
        fetch: (r: Request | string) => {
          const url = typeof r === "string" ? r : r.url;
          return url.endsWith("/feat/core.bin")
            ? Promise.resolve(new Response("down", { status: 500 }))
            : env.ASSETS.fetch(r);
        },
      },
    } as unknown as typeof env;
    const ask = async (bindings: typeof env) => {
      const res = await call(
        `/v1/search/rank?q=${encodeURIComponent(q)}`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(cand),
        },
        working,
        bindings,
      );
      expect(res.status).toBe(200);
      return (await res.json()) as { results: unknown[]; degraded: string[] };
    };
    resetIndexState();
    const bad = await ask(broken);
    expect(bad.degraded).toContain("features");
    expect(bad.results.length).toBeGreaterThan(0);
    resetIndexState();
    expect((await ask(env)).degraded).not.toContain("features");
  });

  it("the embed request loads the features the rank request needs", async () => {
    resetIndexState();
    const paths: string[] = [];
    const watched = {
      ...env,
      ASSETS: {
        fetch: (r: Request | string) => {
          paths.push(typeof r === "string" ? r : r.url);
          return env.ASSETS.fetch(r);
        },
      },
    } as unknown as typeof env;
    await call("/v1/search/embed?q=transformers", {}, working, watched);
    expect(paths.filter((p) => p.endsWith("/feat/core.bin"))).toHaveLength(1);
    resetIndexState();
  });

  it("orders the candidates by the learned model when the browser sends its scores", async () => {
    const q = "language models";
    const cand = await browserCandidates(q);
    const res = await rank(`q=${encodeURIComponent(q)}&explain=true&size=50`, cand);
    expect(res.status).toBe(200);
    const body = (await res.json()) as {
      degraded: string[];
      results: {
        doc: number;
        explain: {
          ltr: { score: number; final: number; citation_level: number } | null;
          rrf: number;
        };
      }[];
      stats: { ltr_model: string | null };
    };
    expect(body.degraded).not.toContain("ltr");
    expect(body.stats.ltr_model).toBe("ltr-fixture");
    const scores = body.results.map((r) => r.explain.ltr?.final as number);
    expect(scores).toEqual([...scores].sort((a, b) => b - a));
    // The citation boost separates the final score from the model's.
    const levels = body.results.map((r) => r.explain.ltr?.citation_level as number);
    expect(levels.every((l) => l >= 0 && l <= 15)).toBe(true);
    expect(new Set(levels).size).toBeGreaterThan(1);
    // The model changes the order: it is not the fused (RRF) order.
    const rrf = body.results.map((r) => r.explain.rrf);
    expect(rrf).not.toEqual([...rrf].sort((a, b) => b - a));
  });

  it("an older page that sends no scores gets RRF order and degraded: ltr", async () => {
    const q = "language models";
    const { lex_scores: _s, lex_title_hits: _t, ...cand } = await browserCandidates(q);
    const res = await rank(`q=${encodeURIComponent(q)}&explain=true`, cand);
    const body = (await res.json()) as {
      degraded: string[];
      results: { explain: { ltr: unknown; rrf: number } }[];
    };
    expect(body.degraded).toContain("ltr");
    const rrf = body.results.map((r) => r.explain.rrf);
    expect(rrf).toEqual([...rrf].sort((a, b) => b - a));
    for (const r of body.results) expect(r.explain.ltr).toBeNull();
  });

  it("a non-relevance sort is not reordered by the model", async () => {
    const q = "language models";
    const res = await rank(`q=${encodeURIComponent(q)}&sort=recent`, await browserCandidates(q));
    const body = (await res.json()) as { degraded: string[]; results: { doc: number }[] };
    expect(body.degraded).not.toContain("ltr");
    const years = body.results.map((r) => 2015 + (r.doc % 11));
    expect(years).toEqual([...years].sort((a, b) => b - a));
  });

  it("keeps the browser's degraded flags and adds its own", async () => {
    const res = await rank("q=transformers&mode=standard", {
      v: 1,
      lex: [1, 2, 3],
      dense: null,
      degraded: ["dense_pending"],
    });
    const body = (await res.json()) as { degraded: string[] };
    expect(body.degraded).toContain("dense_pending");
    expect(body.degraded).toContain("ltr");
  });

  it("rejects malformed or oversized bodies as problem+json", async () => {
    const cases: [string, unknown][] = [
      ["not json", "{"],
      ["unknown key", { v: 1, lex: [], dense: null, sneaky: 1 }],
      ["negative id", { v: 1, lex: [-1], dense: null }],
      ["id out of range", { v: 1, lex: [10_000_000], dense: null }],
      ["too many ids", { v: 1, lex: Array.from({ length: 1001 }, (_, i) => i), dense: null }],
      ["missing version", { lex: [], dense: null }],
      ["unknown flag", { v: 1, lex: [], dense: null, degraded: ["ltr"] }],
      [
        "scores not aligned",
        { v: 1, lex: [1, 2], lex_scores: [3], lex_title_hits: [0, 0], dense: null },
      ],
      [
        "title hits over 255",
        { v: 1, lex: [1], lex_scores: [3], lex_title_hits: [256], dense: null },
      ],
      [
        "score not a number",
        { v: 1, lex: [1], lex_scores: ["x"], lex_title_hits: [0], dense: null },
      ],
      ["oversized", `{"v":1,"lex":[${"1,".repeat(MAX_BODY_BYTES / 2)}1],"dense":null}`],
    ];
    for (const [name, body] of cases) {
      const res = await rank("q=transformers", body);
      expect(res.status, name).toBe(400);
      expect(res.headers.get("content-type"), name).toBe("application/problem+json");
    }
  });

  it("refuses candidates from another index version with 409", async () => {
    const res = await rank("q=transformers", { v: 2, lex: [1], dense: null });
    expect(res.status).toBe(409);
    expect(await res.json()).toMatchObject({ index_version: 1 });
  });

  it("validates the query string like GET /v1/search", async () => {
    const res = await rank("q=a&size=51", { v: 1, lex: [], dense: null });
    expect(res.status).toBe(400);
  });
});
