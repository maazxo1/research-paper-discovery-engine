import { env } from "cloudflare:test";
import { exports } from "cloudflare:workers";
import { describe, expect, it } from "vitest";

const call = (path: string) => exports.default.fetch(new Request(`https://rpde.test${path}`));

describe("GET /v1/papers/{key}", () => {
  it("returns the paper, its ids and ranked neighbours", async () => {
    const { doi: _doi, doc: _doc, ...expected } = env.TEST_FIXTURE.paper42;
    const res = await call(`/v1/papers/${encodeURIComponent(expected.key)}?neighbours=3`);
    expect(res.status).toBe(200);
    expect(res.headers.get("x-index-version")).toBe("1");
    expect(res.headers.get("server-timing")).toMatch(/^idx;dur=\d+;desc="\d+ reads"$/);
    const body = (await res.json()) as { index_version: number; paper: Record<string, unknown> };
    expect(body.index_version).toBe(1);
    expect(body.paper).toMatchObject(expected);
    const refs = body.paper.references as { total: number; items: unknown[] };
    expect(refs.items.length).toBeLessThanOrEqual(3);
  });

  it("accepts DOIs with slashes, unencoded, and DOI URLs", async () => {
    const d = env.TEST_FIXTURE.withDoi;
    for (const key of [`doi:${d.doi}`, d.doi, `https://doi.org/${d.doi}`]) {
      const res = await call(`/v1/papers/${key}`);
      expect(res.status, key).toBe(200);
      expect(((await res.json()) as { paper: { title: string } }).paper.title).toBe(d.title);
    }
  });

  it("404s unknown and malformed keys as problem+json, 400s bad parameters", async () => {
    for (const key of ["oa:W1", "nonsense"]) {
      const res = await call(`/v1/papers/${key}`);
      expect(res.status).toBe(404);
      expect(res.headers.get("content-type")).toBe("application/problem+json");
    }
    expect((await call("/v1/papers/oa:W1?neighbours=99")).status).toBe(400);
    expect((await call("/v1/papers/%E0%A4%A")).status).toBe(400);
    expect((await call(`/v1/papers/${"x".repeat(300)}`)).status).toBe(400);
  });
});
