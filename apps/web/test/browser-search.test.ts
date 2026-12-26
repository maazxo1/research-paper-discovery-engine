/**
 * The browser search engine (ADR-031) against the fixture index, with the Worker's two
 * endpoints answered by a fake `fetch` that records what the browser sends.
 */
import { encodeVectorB64 } from "@rpde/codecs";
import { type AssetSource, memorySource } from "@rpde/index-access";
import { buildIndex } from "@rpde/index-builder";
import { fixtureCorpus } from "@rpde/index-builder/fixture";
import { paths } from "@rpde/index-format";
import { describe, expect, it } from "vitest";
import { browserSearchApi } from "../src/lib/browser-search.js";
import { createIndexClient } from "../src/lib/index-client.js";
import type { SearchApi, SearchResponse } from "../src/lib/search-api.js";

const corpus = fixtureCorpus();
const built = buildIndex(corpus, {
  indexVersion: 1,
  builtAt: "2026-12-23T00:00:00Z",
  gitSha: "test",
  snapshot: "fixture",
  skipAnnGate: true,
});
const files = [
  ...built.files,
  { path: paths.manifest, bytes: new TextEncoder().encode(JSON.stringify(built.manifest)) },
];
const space = built.manifest.vector;
const unitVector = () => {
  const v = new Float32Array(space.dim);
  v[0] = 1;
  return v;
};

interface RankCall {
  readonly query: URLSearchParams;
  readonly body: {
    v: number;
    lex: number[] | null;
    dense: number[] | null;
    pins: number[];
    df: Record<string, number>;
    degraded: string[];
    partial: boolean;
  };
}

/** A stand-in Worker: `/v1/search/embed` and `/v1/search/rank`, with knobs per test. */
function fakeWorker(
  opts: { embed?: (q: string) => Promise<Response>; rankStatus?: () => number } = {},
) {
  const ranks: RankCall[] = [];
  const embeds: string[] = [];
  const fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), "https://rpde.test");
    if (url.pathname === "/v1/search/embed") {
      const q = url.searchParams.get("q") ?? "";
      embeds.push(q);
      if (opts.embed) return opts.embed(q);
      return Response.json({
        model: space.model,
        dim: space.dim,
        query_instruction: space.query_instruction,
        vector: encodeVectorB64(unitVector()),
        degraded: [],
      });
    }
    if (url.pathname === "/v1/search/rank") {
      const body = JSON.parse(String(init?.body)) as RankCall["body"];
      ranks.push({ query: url.searchParams, body });
      const status = opts.rankStatus?.() ?? 200;
      if (status !== 200) {
        return new Response(JSON.stringify({ title: "Index version changed" }), {
          status,
          headers: { "content-type": "application/problem+json" },
        });
      }
      const ids = [...body.pins, ...(body.lex ?? []), ...(body.dense ?? [])];
      const response: SearchResponse = {
        index_version: body.v,
        query: { raw: url.searchParams.get("q") ?? "", class: "keyword", terms: [], warnings: [] },
        degraded: body.degraded,
        partial: body.partial,
        pool: ids.length,
        page: 1,
        size: 20,
        results: ids.slice(0, 20).map((doc) => ({ doc, is_new: false, card: null })),
        facets: { year: [], field: [] },
      };
      return Response.json(response);
    }
    return new Response("not found", { status: 404 });
  }) as typeof globalThis.fetch;
  return { fetch, ranks, embeds };
}

const noFallback: SearchApi = () => Promise.reject(new Error("fallback must not run"));
const qs = (q: string, extra: Record<string, string> = {}) =>
  new URLSearchParams({ q, mode: "quick", size: "20", ...extra }).toString();

describe("browserSearchApi", () => {
  it("retrieves in the browser and sends both candidate lists to rank", async () => {
    const w = fakeWorker();
    const api = browserSearchApi({
      getClient: createIndexClient(memorySource(files)),
      fetch: w.fetch,
      fallback: noFallback,
    });
    const doc = corpus.docs[42];
    if (doc === undefined) throw new Error("fixture");
    const r = await api(qs(doc.title));
    expect(w.embeds).toEqual([doc.title]);
    expect(w.ranks).toHaveLength(1);
    const body = w.ranks[0]?.body;
    expect(body?.v).toBe(1);
    expect(body?.lex?.length).toBeGreaterThan(0);
    expect(body?.dense?.length).toBeGreaterThan(0);
    expect(body?.degraded).toEqual([]);
    expect(Object.keys(body?.df ?? {}).length).toBeGreaterThan(0);
    expect(r.results.length).toBeGreaterThan(0);
  });

  it("passes new papers near the query on to rank", async () => {
    const delta_dense = { ids: [2 ** 31 + 4], scores: [0.7] };
    const w = fakeWorker({
      embed: async () =>
        Response.json({
          model: space.model,
          dim: space.dim,
          query_instruction: space.query_instruction,
          vector: encodeVectorB64(unitVector()),
          degraded: [],
          delta_dense,
        }),
    });
    const api = browserSearchApi({
      getClient: createIndexClient(memorySource(files)),
      fetch: w.fetch,
      fallback: noFallback,
    });
    await api(qs("language model"));
    expect(w.ranks.at(-1)?.body).toMatchObject({ delta_dense });
  });

  it("over-fetches when filters are set (the Worker post-filters)", async () => {
    const w = fakeWorker();
    const api = browserSearchApi({
      getClient: createIndexClient(memorySource(files)),
      fetch: w.fetch,
      fallback: noFallback,
    });
    await api(qs("language models"));
    await api(qs("language models", { year_min: "2020" }));
    const [plain, filtered] = w.ranks.map((c) => c.body.lex?.length ?? 0);
    expect(plain).toBeLessThanOrEqual(300);
    expect(filtered).toBeGreaterThan(plain as number);
    expect(w.ranks[1]?.query.get("year_min")).toBe("2020");
  });

  it("shows keyword results first when the vector is late, then the full answer", async () => {
    let releaseEmbed: () => void = () => {};
    const gate = new Promise<void>((r) => {
      releaseEmbed = r;
    });
    const w = fakeWorker({
      embed: async () => {
        await gate;
        return Response.json({
          model: space.model,
          dim: space.dim,
          query_instruction: space.query_instruction,
          vector: encodeVectorB64(unitVector()),
          degraded: [],
        });
      },
    });
    const api = browserSearchApi({
      getClient: createIndexClient(memorySource(files)),
      fetch: w.fetch,
      fallback: noFallback,
      denseGraceMs: 5,
    });
    const partials: SearchResponse[] = [];
    const done = api(qs("language models"), undefined, (p) => partials.push(p));
    await new Promise((r) => setTimeout(r, 60));
    expect(partials).toHaveLength(1);
    expect(partials[0]?.degraded).toContain("dense_pending");
    expect(w.ranks[0]?.body.dense).toBeNull();
    releaseEmbed();
    const final = await done;
    expect(final.degraded).not.toContain("dense_pending");
    expect(w.ranks.at(-1)?.body.dense?.length).toBeGreaterThan(0);
  });

  it("answers lexically when the vector comes from another model", async () => {
    const w = fakeWorker({
      embed: async () =>
        Response.json({
          model: "@cf/other/model",
          dim: space.dim,
          query_instruction: space.query_instruction,
          vector: encodeVectorB64(unitVector()),
          degraded: [],
        }),
    });
    const api = browserSearchApi({
      getClient: createIndexClient(memorySource(files)),
      fetch: w.fetch,
      fallback: noFallback,
    });
    await api(qs("language models"));
    expect(w.ranks[0]?.body.dense).toBeNull();
    expect(w.ranks[0]?.body.degraded).toEqual(["dense"]);
  });

  it("reports an exhausted embedding budget", async () => {
    const w = fakeWorker({
      embed: async () =>
        Response.json({
          model: space.model,
          dim: space.dim,
          query_instruction: space.query_instruction,
          vector: null,
          degraded: ["dense_budget"],
        }),
    });
    const api = browserSearchApi({
      getClient: createIndexClient(memorySource(files)),
      fetch: w.fetch,
      fallback: noFallback,
    });
    await api(qs("language models"));
    expect(w.ranks[0]?.body.degraded).toEqual(["dense_budget"]);
  });

  it("tells a rate limit apart from a used-up day", async () => {
    const w = fakeWorker({ embed: async () => new Response("{}", { status: 429 }) });
    const api = browserSearchApi({
      getClient: createIndexClient(memorySource(files)),
      fetch: w.fetch,
      fallback: noFallback,
    });
    await api(qs("language models"));
    expect(w.ranks[0]?.body.degraded).toEqual(["dense_rate"]);
  });

  it("reloads the manifest and retries once when the index version changed (409)", async () => {
    let n = 0;
    const w = fakeWorker({ rankStatus: () => (n++ === 0 ? 409 : 200) });
    let opened = 0;
    const counting: AssetSource = {
      get: (path) => {
        if (path === paths.manifest) opened++;
        return memorySource(files).get(path);
      },
    };
    const api = browserSearchApi({
      getClient: createIndexClient(counting),
      fetch: w.fetch,
      fallback: noFallback,
    });
    const r = await api(qs("language models"));
    expect(r.results.length).toBeGreaterThan(0);
    expect(w.ranks).toHaveLength(2);
    expect(opened).toBe(2);
  });

  it("falls back to the server search when the index cannot be opened", async () => {
    const w = fakeWorker();
    const broken: AssetSource = { get: async () => null };
    const seen: string[] = [];
    const fallback: SearchApi = async (query) => {
      seen.push(query);
      return {
        index_version: 1,
        query: { raw: "x", class: "keyword", terms: [], warnings: [] },
        degraded: [],
        partial: false,
        pool: 0,
        page: 1,
        size: 20,
        results: [],
        facets: { year: [], field: [] },
      };
    };
    const api = browserSearchApi({
      getClient: createIndexClient(broken),
      fetch: w.fetch,
      fallback,
    });
    await api(qs("language models"));
    expect(seen).toEqual([qs("language models")]);
    expect(w.ranks).toHaveLength(0);
  });

  it("passes rank failures through as SearchError (no fallback)", async () => {
    const w = fakeWorker({ rankStatus: () => 503 });
    const api = browserSearchApi({
      getClient: createIndexClient(memorySource(files)),
      fetch: w.fetch,
      fallback: noFallback,
    });
    await expect(api(qs("language models"))).rejects.toMatchObject({
      name: "SearchError",
      status: 503,
    });
  });
});
