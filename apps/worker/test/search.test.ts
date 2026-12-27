import { createExecutionContext, env, waitOnExecutionContext } from "cloudflare:test";
import { termCapWarning } from "@rpde/query-parser";
import { DELTA_ID_BASE, SERVER_BUDGET } from "@rpde/search";
import { beforeEach, describe, expect, it } from "vitest";
import { reportedNeurons } from "../src/ai/call.js";
import { BUCKETS, budget, validReservation } from "../src/budget.js";
import {
  clearEmbedMemory,
  EMBED_DIM,
  type Embedder,
  normalizeQueryText,
  workersAiEmbedder,
} from "../src/embed.js";
import {
  EMBED_MODEL,
  embedderMatches,
  QUERY_INSTRUCTION,
  queryReserve,
  type VectorSpace,
} from "../src/embedder.js";
import { createApp } from "../src/index.js";
import { resetDeltaCount, sourceUrl } from "../src/search/delta.js";

// ---- helpers --------------------------------------------------------------------------------

/** A deterministic stand-in for the query embedder: the same text always maps to the same unit vector. */
function fakeVector(text: string): Float32Array {
  let h = 2166136261;
  for (const ch of text) h = Math.imul(h ^ (ch.codePointAt(0) as number), 16777619) >>> 0;
  const v = new Float32Array(EMBED_DIM);
  for (let i = 0; i < EMBED_DIM; i++) {
    h = Math.imul(h ^ (h >>> 15), 2246822507) >>> 0;
    v[i] = h / 2 ** 32 - 0.5;
  }
  return v;
}

const working: Embedder = {
  embed: async (text) => ({ ok: true, vector: fakeVector(text), source: "ai", neurons: 0.02 }),
};
const exhausted: Embedder = { embed: async () => ({ ok: false, reason: "budget" }) };
/** Lexical ranking only: the fake vectors are random, so they would add noise to title tests. */
const lexicalOnly = exhausted;

interface SearchBody {
  index_version: number;
  query: { class: string; terms: string[]; warnings: string[]; filters: Record<string, unknown> };
  degraded: string[];
  partial: boolean;
  pool: number;
  page: number;
  size: number;
  results: { doc: number; is_new: boolean; card: unknown; explain?: Record<string, unknown> }[];
  facets: { year: [number, number][]; field: [number, number][] };
  stats?: { reads: number; bytes: number };
}

async function search(
  qs: string,
  embedder: Embedder = working,
): Promise<{ res: Response; body: SearchBody }> {
  const app = createApp({ embedder: () => embedder });
  const ctx = createExecutionContext();
  const res = await app.fetch(new Request(`https://rpde.test/v1/search?${qs}`), env, ctx);
  await waitOnExecutionContext(ctx);
  return { res, body: (await res.json()) as SearchBody };
}

const q = (s: string): string => encodeURIComponent(s);
const P42 = env.TEST_FIXTURE.paper42;

// ---- BudgetDO -------------------------------------------------------------------------------

describe("BudgetDO", () => {
  it("charges reservations up to the daily cap and reconciles to the exact cost", async () => {
    const stub = budget(env);
    const cap = BUCKETS.rerank;
    // Noon UTC: before 18:00 rerank cannot borrow from reserve.
    const noon = Date.UTC(2026, 11, 23, 12);
    const a = await stub.reserve("rerank", cap - 1, noon);
    expect(a).toMatchObject({ ok: true, used: cap - 1, cap, bucket: "rerank" });
    expect((await stub.reserve("rerank", 2, noon)).ok).toBe(false); // would exceed the cap
    await stub.reconcile("rerank", a.day, cap - 1, cap - 3); // the call cost less
    expect((await stub.reserve("rerank", 2, noon)).ok).toBe(true);
    const snap = await stub.snapshot(noon);
    expect(snap.rerank.used).toBeCloseTo(cap - 1, 6);
    expect(snap.deep.used).toBe(0); // buckets are independent
  });

  it("rejects unknown buckets and negative or non-finite amounts", () => {
    expect(validReservation("deep", 0.5)).toBe(true);
    expect(validReservation("nope", 1)).toBe(false);
    expect(validReservation("toString", 1)).toBe(false); // own keys only
    expect(validReservation("deep", -1)).toBe(false);
    expect(validReservation("deep", Number.NaN)).toBe(false);
  });
});

// ---- query embedder -------------------------------------------------------------------------

describe("workersAiEmbedder", () => {
  beforeEach(() => clearEmbedMemory());

  interface Call {
    readonly model: string;
    readonly input: Record<string, unknown>;
  }

  /** Records every Workers AI call; `calls` holds the query texts sent. */
  function fakeAi(calls: string[], out: (text: string) => unknown, log: Call[] = []): Env {
    return {
      ...env,
      AI: {
        run: async (model: string, input: Record<string, unknown>) => {
          log.push({ model, input });
          const text = (input.queries as string[] | undefined)?.[0] ?? "";
          calls.push(text);
          return out(text);
        },
      } as unknown as Ai,
    };
  }

  it("sends queries to the index's model with the instruction pinned", async () => {
    const log: Call[] = [];
    const ctx = createExecutionContext();
    const r = await workersAiEmbedder(
      fakeAi([], (t) => ({ data: [Array.from(fakeVector(t))] }), log),
    ).embed("instruction pinning case", ctx);
    await waitOnExecutionContext(ctx);
    expect(r.ok).toBe(true);
    // `queries` (not `text`/`documents`): Workers AI applies the instruction only there.
    expect(log).toEqual([
      {
        model: EMBED_MODEL,
        input: { queries: ["instruction pinning case"], instruction: QUERY_INSTRUCTION },
      },
    ]);
  });

  it("normalises, then serves memory → D1 → model, metering only model calls", async () => {
    const calls: string[] = [];
    const e = fakeAi(calls, (t) => ({
      data: [Array.from(fakeVector(t))],
      usage: { neurons: 0.02 },
    }));
    const embedder = workersAiEmbedder(e);
    const ctx = createExecutionContext();
    const text = "  Graph   neural\u0020networks ";
    const first = await embedder.embed(text, ctx);
    await waitOnExecutionContext(ctx);
    expect(first).toMatchObject({ ok: true, source: "ai", neurons: 0.02 });
    expect(calls).toEqual([normalizeQueryText(text)]);

    expect(await embedder.embed("graph neural networks".replace("g", "G"), ctx)).toMatchObject({
      source: "memory",
    });
    clearEmbedMemory();
    const fromD1 = await embedder.embed(text, ctx);
    expect(fromD1).toMatchObject({ ok: true, source: "d1", neurons: 0 });
    // f16 round trip stays close to the model output
    if (fromD1.ok && first.ok) {
      for (let i = 0; i < EMBED_DIM; i += 97) {
        expect(fromD1.vector[i]).toBeCloseTo(first.vector[i] as number, 2);
      }
    }
    expect(calls).toHaveLength(1);
  });

  it("returns a budget failure without calling the model when the bucket is empty", async () => {
    const calls: string[] = [];
    const stub = budget(env);
    const snap = await stub.snapshot();
    await stub.reserve("embed_query", Math.max(0, BUCKETS.embed_query - snap.embed_query.used));
    // A spent embed_query borrows from rerank (doc 06 §10): spend that too.
    await stub.reserve("rerank", Math.max(0, BUCKETS.rerank - snap.rerank.used));
    const r = await workersAiEmbedder(fakeAi(calls, () => null)).embed(
      "a query never seen before",
      createExecutionContext(),
    );
    expect(r).toEqual({ ok: false, reason: "budget" });
    expect(calls).toHaveLength(0);
  });

  it("treats malformed model output as an error and reads neurons from meta or usage", async () => {
    const ctx = createExecutionContext();
    const bad = await workersAiEmbedder(fakeAi([], () => ({ data: [[1, 2, 3]] }))).embed(
      "malformed output case",
      ctx,
    );
    await waitOnExecutionContext(ctx);
    // The bucket may be exhausted by the previous test in the same file; both are failures.
    expect(bad.ok).toBe(false);
    expect(reportedNeurons({ meta: { neurons: 0.5 } })).toBe(0.5);
    expect(reportedNeurons({ usage: { neurons: 0.25 } })).toBe(0.25);
    expect(reportedNeurons({ usage: { neurons: "x" } })).toBeNull();
    expect(reportedNeurons(null)).toBeNull();
  });
});

describe("embedder identity", () => {
  const space: VectorSpace = {
    model: EMBED_MODEL,
    dim: EMBED_DIM,
    query_instruction: QUERY_INSTRUCTION,
  };

  it("accepts only an index embedded by the same model, dimension and instruction", () => {
    expect(embedderMatches(space)).toBe(true);
    expect(embedderMatches({ ...space, model: "@cf/baai/bge-m3" })).toBe(false);
    expect(embedderMatches({ ...space, dim: 768 })).toBe(false);
    expect(embedderMatches({ ...space, query_instruction: null })).toBe(false);
    expect(embedderMatches({ ...space, query_instruction: `${QUERY_INSTRUCTION}.` })).toBe(false);
  });

  it("reserves an upper bound that grows with the query and stays small", () => {
    // Spike 05b: 200 short queries averaged 29 tokens, 0.031 neurons each.
    expect(queryReserve("graph neural networks")).toBeGreaterThan(0.031);
    expect(queryReserve("x".repeat(500))).toBeGreaterThan(queryReserve("short"));
    // The 500-character maximum: (32 + 250) tokens at 1,075 neurons per million.
    expect(queryReserve("x".repeat(500))).toBeCloseTo(0.303, 3);
  });
});

// ---- GET /v1/search -------------------------------------------------------------------------

describe("GET /v1/search", () => {
  beforeEach(() => resetDeltaCount());

  it("fuses both lists when the embedder works", async () => {
    const { body } = await search(`q=${q(P42.title)}&mode=quick&explain=true`);
    expect(body.degraded).toEqual([]);
    expect(body.results.some((r) => r.explain?.dense_rank !== null)).toBe(true);
    expect(body.results.some((r) => r.explain?.lex_rank !== null)).toBe(true);
  });

  it("finds a paper by its title, with headers and a well-formed body", async () => {
    const { res, body } = await search(`q=${q(P42.title)}&mode=quick&explain=true`, lexicalOnly);
    expect(res.status).toBe(200);
    expect(res.headers.get("x-index-version")).toBe("1");
    expect(res.headers.get("cache-control")).toBe("private, max-age=60");
    expect(res.headers.get("server-timing")).toMatch(/retrieve;dur=[\d.]+.*total;dur=[\d.]+/);
    expect(body.index_version).toBe(1);
    expect(body.partial).toBe(false);
    expect(body.degraded).toEqual(["dense_budget"]);
    expect(body.results.length).toBe(20);
    // The fixture repeats each title 3× with different prefixes; the exact paper ranks top 3.
    const top3 = body.results.slice(0, 3).map((r) => r.doc);
    expect(top3).toContain(P42.doc);
    const hit = body.results.find((r) => r.doc === P42.doc);
    expect(hit?.explain?.lex_rank).toBeLessThanOrEqual(3);
    expect(body.stats?.reads).toBeLessThanOrEqual(22);
    expect(body.stats?.bytes).toBeLessThanOrEqual(1.6 * 1024 * 1024);
  });

  it("merges new papers from D1 with an inline card and a source link", async () => {
    const id = DELTA_ID_BASE + 1;
    const title = "Quorbatic lattices for sparse retrieval";
    await env.DB.batch([
      env.DB.prepare(
        `INSERT INTO delta_papers (id, doi, title, abstract, authors, authors_json, year, flags,
                                   source, source_updated_at)
         VALUES (?1, '10.5555/quorb', ?2, 'We study quorbatic lattices.', 'Ada Lovelace',
                 '["Ada Lovelace"]', 2026, 1, 'openalex', '2026-12-22')`,
      ).bind(id, title),
      env.DB.prepare(
        "INSERT INTO delta_fts (rowid, title, abstract, authors) VALUES (?1, ?2, ?3, ?4)",
      ).bind(id, title, "We study quorbatic lattices.", "Ada Lovelace"),
      env.DB.prepare("UPDATE delta_stats SET v = 1 WHERE k = 'n_papers'"),
    ]);
    const { body } = await search(`q=quorbatic&mode=quick`, lexicalOnly);
    const hit = body.results.find((r) => r.is_new);
    expect(hit?.doc).toBe(id);
    expect(hit?.card).toMatchObject({
      title,
      authors: ["Ada Lovelace"],
      year: 2026,
      is_oa: true,
      retracted: false,
      url: "https://doi.org/10.5555/quorb",
    });
  });

  it("links new papers to DOI, then arXiv, then OpenAlex", () => {
    expect(sourceUrl({ doi: "10.1/x", arxiv_id: "2501.1", openalex_id: 7 })).toBe(
      "https://doi.org/10.1/x",
    );
    expect(sourceUrl({ doi: null, arxiv_id: "2501.1", openalex_id: 7 })).toBe(
      "https://arxiv.org/abs/2501.1",
    );
    expect(sourceUrl({ doi: "", arxiv_id: null, openalex_id: 7 })).toBe("https://openalex.org/W7");
    expect(sourceUrl({ doi: null, arxiv_id: null, openalex_id: null })).toBeNull();
  });

  it("degrades to lexical-only when the embedding budget is exhausted", async () => {
    const { res, body } = await search(`q=${q(P42.title)}&mode=quick&explain=true`, exhausted);
    expect(res.status).toBe(200);
    expect(body.degraded).toContain("dense_budget");
    expect(body.results.length).toBeGreaterThan(0);
    for (const r of body.results) expect(r.explain?.dense_rank).toBeNull();
  });

  it("names its own smaller term cap when a long query is cut (SERVER_BUDGET)", async () => {
    const long = "graph neural networks for molecular property prediction with attention";
    const { body } = await search(`q=${q(long)}&mode=quick`, lexicalOnly);
    expect(body.query.terms).toHaveLength(SERVER_BUDGET.maxTerms);
    expect(body.query.warnings).toContain(termCapWarning(SERVER_BUDGET.maxTerms));
    expect(body.query.warnings.filter((w) => w.includes("terms are used"))).toHaveLength(1);
  });

  it("standard mode orders by the learned model and explains it", async () => {
    const { body } = await search(`q=${q("language models")}&explain=true`);
    expect(body.degraded).not.toContain("ltr");
    const ex = body.results.map((r) => r.explain as { ltr: { final: number; top: unknown[] } });
    const scores = ex.map((e) => e.ltr.final);
    expect(scores).toEqual([...scores].sort((a, b) => b - a));
    expect(ex[0]?.ltr.top.length).toBeGreaterThan(0);
  });

  it("quick mode keeps the fused order: no learned ranker", async () => {
    const { body } = await search(`q=${q("language models")}&mode=quick&explain=true`);
    expect(body.degraded).not.toContain("ltr");
    for (const r of body.results) expect((r.explain as { ltr: unknown }).ltr).toBeNull();
  });

  it("applies feature filters to every result", async () => {
    const { body } = await search(
      `q=${q("language models")}&mode=quick&year_min=2018&year_max=2020&oa=true&field=2`,
    );
    expect(body.results.length).toBeGreaterThan(0);
    for (const { doc } of body.results) {
      expect(2015 + (doc % 11)).toBeGreaterThanOrEqual(2018);
      expect(2015 + (doc % 11)).toBeLessThanOrEqual(2020);
      expect(doc % 2).toBe(1); // open access = odd ids in the fixture
      expect(1 + ((doc % 7) % 3)).toBe(2);
    }
    for (const [y] of body.facets.year) expect(y >= 2018 && y <= 2020).toBe(true);
  });

  it("hides retracted papers unless asked, and honours the type filter", async () => {
    const R = env.TEST_FIXTURE.retracted;
    const hidden = await search(`q=${q(R.title)}&mode=quick&size=50`, lexicalOnly);
    expect(hidden.body.results.map((r) => r.doc)).not.toContain(R.doc);
    const shown = await search(
      `q=${q(R.title)}&mode=quick&size=50&exclude_retracted=false`,
      lexicalOnly,
    );
    expect(shown.body.results.map((r) => r.doc)).toContain(R.doc);
    const pre = await search(`q=${q("language models type:preprint")}&mode=quick`);
    for (const { doc } of pre.body.results) expect(doc % 7).toBe(0);
  });

  it("pages through the pool without overlap", async () => {
    const a = await search(`q=${q("language models")}&mode=quick&size=10&page=1`);
    const b = await search(`q=${q("language models")}&mode=quick&size=10&page=2`);
    const ida = a.body.results.map((r) => r.doc);
    const idb = b.body.results.map((r) => r.doc);
    expect(ida).toHaveLength(10);
    expect(idb.filter((d) => ida.includes(d))).toEqual([]);
    expect(a.body.pool).toBe(b.body.pool);
  });

  it("pins a pasted DOI at rank 1", async () => {
    const d = env.TEST_FIXTURE.withDoi;
    const { body } = await search(`q=${q(`doi:${d.doi}`)}&mode=quick&explain=true`);
    expect(body.query.class).toBe("navigational");
    expect(body.results[0]?.doc).toBe(d.doc);
    expect(body.results[0]?.explain?.pinned).toBe(true);
  });

  it("re-sorts by year within the pool", async () => {
    const { body } = await search(`q=${q("language models")}&mode=quick&sort=recent&size=50`);
    const years = body.results.map((r) => 2015 + (r.doc % 11));
    expect(years).toEqual([...years].sort((x, y) => y - x));
  });

  it("validates parameters as problem+json", async () => {
    for (const qs of [
      "",
      "q=",
      `q=${"x".repeat(501)}`,
      "q=a&size=51",
      "q=a&year_min=2020&year_max=2010",
      "q=a&sort=nope",
    ]) {
      const { res } = await search(qs);
      expect(res.status, qs).toBe(400);
      expect(res.headers.get("content-type")).toBe("application/problem+json");
    }
  });

  it("skips the delta segment while it is empty (no FTS query)", async () => {
    const { body } = await search(`q=${q("graph neural networks")}&mode=quick&explain=true`);
    expect(body.degraded).not.toContain("delta");
    expect(body.results.every((r) => !r.is_new)).toBe(true);
  });
});
