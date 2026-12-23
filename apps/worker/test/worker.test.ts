import { env } from "cloudflare:test";
import { exports } from "cloudflare:workers";
import { describe, expect, it } from "vitest";

const call = (path: string, init?: RequestInit) =>
  exports.default.fetch(new Request(`https://rpde.test${path}`, init));

describe("HTTP basics", () => {
  it("GET /v1/health reports status and delta size", async () => {
    const res = await call("/v1/health");
    expect(res.status).toBe(200);
    expect(res.headers.get("x-request-id")).toMatch(/^[\w-]{8,64}$/);
    expect(res.headers.get("server-timing")).toMatch(/^d1;dur=\d+/);
    expect(res.headers.get("x-index-version")).toBe("1");
    expect(await res.json()).toMatchObject({
      status: "ok",
      index_version: 1,
      index_docs: 600,
      delta_count: 0,
    });
  });

  it("propagates a well-formed incoming request id and rejects malformed ones", async () => {
    const ok = await call("/v1/health", { headers: { "x-request-id": "trace-12345678" } });
    expect(ok.headers.get("x-request-id")).toBe("trace-12345678");
    const bad = await call("/v1/health", { headers: { "x-request-id": "<script>" } });
    expect(bad.headers.get("x-request-id")).not.toBe("<script>");
  });

  it("unknown routes return RFC 9457 problem+json", async () => {
    const res = await call("/v1/nope");
    expect(res.status).toBe(404);
    expect(res.headers.get("content-type")).toBe("application/problem+json");
    expect(await res.json()).toMatchObject({
      type: "https://rpde.dev/problems/not-found",
      status: 404,
      instance: "/v1/nope",
    });
  });
});

/** Phase-0 Spike 03 (local part): FTS5 behaviour for the delta segment. */
describe("D1 FTS5 delta segment", () => {
  const insert = async (id: number, title: string, abstract: string, authors: string) => {
    await env.DB.batch([
      env.DB.prepare(
        `INSERT INTO delta_papers (id, title, abstract, authors, authors_json, source, source_updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, 'arxiv', '2026-12-22')`,
      ).bind(id, title, abstract, authors, JSON.stringify([authors])),
      env.DB.prepare(
        "INSERT INTO delta_fts (rowid, title, abstract, authors) VALUES (?1, ?2, ?3, ?4)",
      ).bind(id, title, abstract, authors),
    ]);
  };

  // Regression (spike 03): remote D1 rejects every MATCH when an external-content FTS
  // column is missing from the content table; local workerd only fails when it reads it.
  it("every delta_fts column exists in its content table", async () => {
    const cols = async (t: string) =>
      (
        await env.DB.prepare(`SELECT name FROM pragma_table_info('${t}')`).all<{ name: string }>()
      ).results.map((r) => r.name);
    const content = new Set(await cols("delta_papers"));
    const fts = await cols("delta_fts");
    expect(fts.length).toBeGreaterThan(0);
    expect(fts.filter((c) => !content.has(c))).toEqual([]);
  });

  it("highlight() reads indexed text back from the content table", async () => {
    await insert(2 ** 31 + 9, "Sparse retrieval", "Learned sparse models.", "Ng");
    const row = await env.DB.prepare(
      "SELECT highlight(delta_fts, 2, '[', ']') AS h FROM delta_fts WHERE delta_fts MATCH 'authors:ng'",
    ).first<{ h: string }>();
    expect(row?.h).toBe("[Ng]");
  });

  it("ranks with column-weighted bm25, stems, and folds diacritics", async () => {
    const base = 2 ** 31;
    await insert(
      base + 1,
      "Graph neural networks for molecules",
      "We study message passing.",
      "Gómez",
    );
    await insert(
      base + 2,
      "A survey of retrieval",
      "Graph-based retrieval augmented generation.",
      "Smith",
    );
    await insert(base + 3, "Unrelated work", "Protein folding with diffusion.", "Lee");

    const { results } = await env.DB.prepare(
      `SELECT rowid AS id, bm25(delta_fts, 3.0, 1.0, 0.5) AS s
       FROM delta_fts WHERE delta_fts MATCH ?1 ORDER BY s LIMIT 10`,
    )
      .bind('"graph"')
      .all<{ id: number; s: number }>();
    // Title match (weight 3) outranks abstract-only match; unrelated doc excluded.
    expect(results.map((r) => r.id)).toEqual([base + 1, base + 2]);

    const stem = await env.DB.prepare("SELECT rowid FROM delta_fts WHERE delta_fts MATCH ?1")
      .bind('"network"') // porter: network == networks
      .all();
    expect(stem.results).toHaveLength(1);

    const accent = await env.DB.prepare("SELECT rowid FROM delta_fts WHERE delta_fts MATCH ?1")
      .bind("authors:gomez") // remove_diacritics 2: Gómez == gomez
      .all();
    expect(accent.results).toHaveLength(1);
  });

  it("enforces the provenance CHECK constraint", async () => {
    await expect(
      env.DB.prepare(
        `INSERT INTO delta_papers (id, title, authors_json, source, source_updated_at)
         VALUES (1, 't', '[]', 'scraped', 'x')`,
      ).run(),
    ).rejects.toThrow(/CHECK constraint/);
  });
});
