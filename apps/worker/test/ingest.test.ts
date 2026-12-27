/** Daily new papers (ADR-040): arXiv harvest, embedding, and finding them in a search. */
import { createExecutionContext, env, waitOnExecutionContext } from "cloudflare:test";
import { decodeBase64, decodeVectorB64 } from "@rpde/codecs";
import { idKey, writeIdMap } from "@rpde/index-format";
import { plan as makePlan } from "@rpde/query-parser";
import { DELTA_ID_BASE } from "@rpde/search";
import { beforeEach, describe, expect, it } from "vitest";
import { budget } from "../src/budget.js";
import { clearEmbedMemory, EMBED_DIM, type Embedder } from "../src/embed.js";
import { EMBED_MODEL } from "../src/embedder.js";
import { createApp } from "../src/index.js";
import { resetIndexState } from "../src/index-state.js";
import { type ArxivPaper, cleanText, PAGE_SIZE, pageUrl, parseFeed } from "../src/ingest/arxiv.js";
import { LAG_DAYS, lastStart, MAX_FAILS, nextSweep } from "../src/ingest/harvest.js";
import { type TickDeps, tick } from "../src/ingest/scheduled.js";
import { resetDeltaCount, searchDelta } from "../src/search/delta.js";
import { mergeByScore, resetDeltaDense, searchDeltaDense } from "../src/search/delta-dense.js";
import type { DocFilter } from "../src/search/filters.js";
import REAL_PAGE from "./fixtures/arxiv-page.xml?raw";

const DAY = 86_400_000;
const NOW = Date.parse("2026-12-24T06:00:00Z");
const MIN = 60_000;

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
function feed(papers: readonly Partial<ArxivPaper>[], total = papers.length): string {
  const entries = papers.map(
    (p) => `<entry><id>http://arxiv.org/abs/${p.arxivId}v2</id><title>${esc(p.title ?? "T")}</title>
      <updated>2026-12-23T00:00:00Z</updated><summary>${esc(p.abstract ?? "Abstract.")}</summary>
      <published>${p.published ?? "2026-12-22"}T01:02:03Z</published>
      ${p.doi ? `<arxiv:doi>${p.doi}</arxiv:doi>` : ""}
      <arxiv:primary_category term="cs.IR"/><author><name>Ada Lovelace</name></author></entry>`,
  );
  return `<feed><opensearch:totalResults>${total}</opensearch:totalResults>${entries.join("")}</feed>`;
}

/** Vector `k`: a one-hot direction, so nearest neighbours are known exactly. */
const oneHot = (k: number): number[] => {
  const v = new Array<number>(EMBED_DIM).fill(-0.001);
  v[k] = 1;
  return v;
};

interface Fake extends TickDeps {
  readonly urls: URL[];
  readonly texts: string[];
}
function fake(respond: (u: URL) => Response | string, neurons = 0.5): Fake {
  const urls: URL[] = [];
  const texts: string[] = [];
  return {
    urls,
    texts,
    fetch: async (u) => {
      urls.push(new URL(u));
      const r = respond(new URL(u));
      return typeof r === "string" ? new Response(r) : r;
    },
    runModel: async (docs) => {
      const at = texts.length;
      texts.push(...docs);
      return { data: docs.map((_, i) => oneHot(at + i)), usage: { neurons } };
    },
  };
}

/** Runs ticks two minutes apart until one is idle; returns what each did. */
async function runUntilIdle(deps: TickDeps, from = NOW, max = 40) {
  const done: Record<string, unknown>[] = [];
  for (let i = 0; i < max; i++) {
    const r = await tick(env, from + i * 2 * MIN, deps);
    if (r.did === "idle") return done;
    done.push(r);
  }
  throw new Error("never idle");
}

const papers = (n: number, prefix = 1): Partial<ArxivPaper>[] =>
  Array.from({ length: n }, (_, i) => ({
    arxivId: `2612.${String(prefix * 10_000 + i).padStart(5, "0")}`,
    title: `Quorbatic study ${i}`,
    abstract: `Paper ${i} about lattices.`,
  }));

/** Serves `list` the way the API does: a page from `start`, and only in the newest window. */
const serve = (list: readonly Partial<ArxivPaper>[]) => (u: URL) => {
  const start = Number(u.searchParams.get("start"));
  return feed(list.slice(start, start + PAGE_SIZE), list.length);
};

const watermarkAt = (ms: number) =>
  env.DB.prepare(
    "INSERT OR REPLACE INTO ingest_state (source, watermark, updated_at) VALUES ('arxiv', ?1, '')",
  )
    .bind(new Date(ms).toISOString())
    .run();

const one = async <T>(sql: string): Promise<T> => (await env.DB.prepare(sql).first<T>()) as T;

beforeEach(async () => {
  await env.DB.batch(
    [
      "INSERT INTO delta_fts (delta_fts) VALUES ('delete-all')",
      "DELETE FROM delta_papers",
      "DELETE FROM delta_vec_pack",
      "DELETE FROM ingest_state",
      "UPDATE delta_stats SET v = 0 WHERE k = 'n_papers'",
    ].map((s) => env.DB.prepare(s)),
  );
  await env.DB.prepare("UPDATE delta_stats SET v = 1 WHERE k = 'next_seq'").run();
  resetIndexState();
  resetDeltaCount();
  resetDeltaDense();
  clearEmbedMemory();
});

describe("arXiv feed", () => {
  it("reads a real page", () => {
    const p = parseFeed(REAL_PAGE);
    expect(p).toMatchObject({ total: 3, entries: 3 });
    expect(p.papers[0]).toMatchObject({
      arxivId: "2612.25653",
      doi: null,
      title: "Length-Sensitive Sample Compression for Finite VC Classes",
      authors: ["Jianghong Zhou", "Hao Rong", "Chen Lin"],
      published: "2026-12-16",
      archive: "cs",
    });
    expect(p.papers[0]?.abstract).toMatch(/^Let \$\\mathcal H\$ be a binary class/);
  });

  it("asks for a window of submission dates, newest first", () => {
    const u = new URL(pageUrl("2026-12-16T02:00:00.000Z", "2026-12-23T02:00:00.000Z", 50));
    expect(u.searchParams.get("search_query")).toContain(
      "submittedDate:[202612160200 TO 202612230200]",
    );
    expect(u.searchParams.get("sortOrder")).toBe("descending");
    expect(u.searchParams.get("start")).toBe("50");
  });

  it("decodes entities once and keeps invalid ones", () => {
    expect(cleanText(" a &lt; b\n &amp;lt; &#233; &#x1F600; &bogus; &#xD800; ")).toBe(
      "a < b &lt; é 😀 &bogus; &#xD800;",
    );
  });

  it("drops withdrawn and incomplete entries but counts them", () => {
    const p = parseFeed(
      feed([
        { arxivId: "2612.00001", abstract: "This paper has been withdrawn by the author." },
        { arxivId: "2612.00002", title: "" },
        { arxivId: "2612.00003" },
      ]),
    );
    expect(p.entries).toBe(3);
    expect(p.papers.map((x) => x.arxivId)).toEqual(["2612.00003"]);
  });

  it("rejects error pages and truncated feeds", () => {
    expect(() => parseFeed("<html>Rate exceeded.</html>")).toThrow(/not a search feed/);
    expect(() => parseFeed(feed(papers(2)).slice(0, -80))).toThrow(/truncated/);
  });
});

describe("sweep windows", () => {
  it("starts once a day at 02:00 UTC and re-reads the last week", () => {
    expect(new Date(lastStart(NOW)).toISOString()).toBe("2026-12-24T02:00:00.000Z");
    expect(nextSweep(NOW - 3 * 3_600_000, NOW)).toBeNull();
    const s = nextSweep(NOW - DAY, NOW);
    expect(Date.parse(s?.from ?? "")).toBe(NOW - LAG_DAYS * DAY);
    expect(Date.parse(s?.to ?? "")).toBe(NOW);
  });

  it("catches up in windows that leave no gap", () => {
    let w = NOW - 28 * DAY;
    let sweeps = 0;
    for (let s = nextSweep(w, NOW); s !== null; s = nextSweep(w, NOW)) {
      expect(Date.parse(s.from)).toBeLessThanOrEqual(w);
      expect(Date.parse(s.to)).toBeGreaterThan(w);
      w = Date.parse(s.to);
      if (++sweeps > 10) throw new Error("no progress");
    }
    expect(w).toBe(NOW);
    expect(sweeps).toBe(4);
  });
});

describe("daily ingest", () => {
  it("stores every new paper once, embeds it, and stops", async () => {
    await watermarkAt(NOW - DAY);
    const list = papers(PAGE_SIZE + 5);
    const deps = fake(serve(list));
    await runUntilIdle(deps);
    expect(deps.urls.map((u) => u.searchParams.get("start"))).toEqual(["0", String(PAGE_SIZE)]);
    expect(await one("SELECT count(*) AS n FROM delta_papers WHERE vec IS NOT NULL")).toEqual({
      n: list.length,
    });
    expect(await one("SELECT v FROM delta_stats WHERE k = 'n_papers'")).toEqual({ v: list.length });
    expect(await one("SELECT sum(n) AS n FROM delta_vec_pack")).toEqual({ n: list.length });
    expect(
      await one("SELECT count(*) AS n FROM delta_fts WHERE delta_fts MATCH 'quorbatic'"),
    ).toEqual({ n: list.length });
    expect(await one("SELECT cursor FROM ingest_state")).toEqual({ cursor: null });
    // Papers are embedded from the same text as the base corpus.
    expect(deps.texts[0]).toBe("Quorbatic study 0. Paper 0 about lattices.");

    // The next day's sweep sees them all again, and adds only the new one.
    const again = fake(serve([...papers(1, 2), ...list]));
    await runUntilIdle(again, NOW + DAY);
    expect(await one("SELECT count(*) AS n, max(id) AS id FROM delta_papers")).toEqual({
      n: list.length + 1,
      id: DELTA_ID_BASE + list.length + 1,
    });
    expect(again.texts).toHaveLength(1);
  });

  it("skips papers the base index already has", async () => {
    await watermarkAt(NOW - DAY);
    const list = papers(3);
    const recent = writeIdMap([{ key: idKey.arxiv(list[1]?.arxivId as string), doc: 7 }]);
    const assets = env.ASSETS;
    const bindings = {
      ...env,
      ASSETS: {
        ...assets,
        fetch: async (u: RequestInfo | URL, init?: RequestInit) =>
          String(u instanceof Request ? u.url : u).endsWith("recent-arxiv.bin")
            ? new Response(recent)
            : assets.fetch(u, init),
      } as typeof assets,
    };
    await tick(bindings, NOW, fake(serve(list)));
    const { results } = await env.DB.prepare("SELECT arxiv_id FROM delta_papers ORDER BY id").all();
    expect(results.map((r) => r.arxiv_id)).toEqual([list[0]?.arxivId, list[2]?.arxivId]);
  });

  it("keeps counts right when two papers share a DOI", async () => {
    await watermarkAt(NOW - DAY);
    const list = papers(3).map((p, i) => (i < 2 ? { ...p, doi: "10.5555/same" } : p));
    await runUntilIdle(fake(serve(list)));
    for (const sql of [
      "SELECT count(*) AS n FROM delta_papers",
      "SELECT count(*) AS n FROM delta_fts WHERE delta_fts MATCH 'quorbatic'",
      "SELECT v AS n FROM delta_stats WHERE k = 'n_papers'",
      "SELECT sum(n) AS n FROM delta_vec_pack",
    ]) {
      expect(await one(sql)).toEqual({ n: 2 });
    }
  });

  it("repeats a failed page, and an empty answer counts as a failure", async () => {
    await watermarkAt(NOW - DAY);
    const list = papers(2);
    const answers = [new Response("busy", { status: 503 }), feed([], 2)];
    const deps = fake((u) => answers.shift() ?? serve(list)(u));
    const did = (await runUntilIdle(deps)).filter((r) => r.step === "harvest");
    expect(did.map((r) => r.did)).toEqual(["failed", "failed", "page"]);
    expect(deps.urls.map((u) => u.searchParams.get("start"))).toEqual(["0", "0", "0"]);
  });

  it("moves past a page that never works", async () => {
    await watermarkAt(NOW - DAY);
    const list = papers(2 * PAGE_SIZE + 1);
    const bad = (u: URL) => u.searchParams.get("start") === String(PAGE_SIZE);
    const deps = fake((u) => (bad(u) ? new Response("", { status: 500 }) : serve(list)(u)));
    await runUntilIdle(deps, NOW, 3 * MAX_FAILS);
    expect(deps.urls.filter(bad)).toHaveLength(MAX_FAILS);
    expect(await one("SELECT count(*) AS n FROM delta_papers")).toEqual({ n: PAGE_SIZE + 1 });
  });

  it("changes nothing when the embedding fails, and refunds the budget", async () => {
    await watermarkAt(NOW - DAY);
    const deps = fake(serve(papers(2)));
    await tick(env, NOW, deps);
    const before = (await budget(env).snapshot()).embed_delta.used;
    const failing = {
      ...deps,
      runModel: async () => {
        throw new Error("model down");
      },
    };
    await expect(tick(env, NOW + 2 * MIN, failing)).rejects.toThrow("model down");
    expect(await one("SELECT count(*) AS n FROM delta_papers WHERE vec IS NULL")).toEqual({ n: 2 });
    expect((await budget(env).snapshot()).embed_delta.used).toBeCloseTo(before, 9);
  });

  it("can be paused, each half on its own", async () => {
    await watermarkAt(NOW - DAY);
    const deps = fake(serve(papers(2)));
    const paused = { ...env, INGEST_PAUSED: "1" };
    expect(await tick(paused, NOW, deps)).toEqual({ did: "idle" });
    expect(deps.urls).toHaveLength(0);
    await tick(env, NOW, deps);
    expect(await tick({ ...paused, EMBED_PAUSED: "1" }, NOW, deps)).toEqual({ did: "idle" });
    expect(deps.texts).toHaveLength(0);
  });
});

describe("new papers in vector search", () => {
  it("merges by score and keeps the list's length", () => {
    const base = { ids: [1, 2, 3], scores: [0.9, 0.5, 0.1] };
    expect(mergeByScore(base, { ids: [70, 71], scores: [0.6, 0.05] })).toEqual([1, 70, 2]);
    expect(mergeByScore(base, { ids: [], scores: [] })).toEqual([1, 2, 3]);
    expect(mergeByScore({ ids: [], scores: [] }, { ids: [70], scores: [1] })).toEqual([70]);
  });

  it("finds the nearest new paper, stores a readable vector, and shows it in a search", async () => {
    await watermarkAt(NOW - DAY);
    const list = papers(12);
    await runUntilIdle(fake(serve(list)));
    const row = await one<{ vec: string; embed_model: string }>(
      `SELECT vec, embed_model FROM delta_papers WHERE id = ${DELTA_ID_BASE + 6}`,
    );
    expect(row.embed_model).toBe(EMBED_MODEL);
    expect(decodeVectorB64(row.vec, EMBED_DIM)[5]).toBe(1);
    const pack = await one<{ recs: string; n: number }>("SELECT recs, n FROM delta_vec_pack");
    expect(decodeBase64(pack.recs)).toHaveLength(pack.n * 132);

    const q = Float32Array.from(oneHot(5)); // the sixth paper's direction
    const near = await searchDeltaDense(env.DB, q);
    expect(near.ids[0]).toBe(DELTA_ID_BASE + 6);
    expect(near.scores[0]).toBeGreaterThan(near.scores[1] as number);

    const embedder: Embedder = {
      embed: async () => ({ ok: true, vector: q, source: "ai", neurons: 0 }),
    };
    const get = async (path: string, init?: RequestInit) => {
      const ctx = createExecutionContext();
      const app = createApp({ embedder: () => embedder });
      const res = await app.fetch(new Request(`https://rpde.test${path}`, init), env, ctx);
      await waitOnExecutionContext(ctx);
      return res;
    };
    // The words match no new paper: only the vector can find it.
    const emb = await get("/v1/search/embed?q=language+model");
    expect(emb.headers.get("cache-control")).toBe("private, max-age=3600");
    const { delta_dense } = (await emb.json()) as {
      delta_dense: { ids: number[]; scores: number[] };
    };
    expect(delta_dense.ids[0]).toBe(DELTA_ID_BASE + 6);

    const rank = async (qs: string) => {
      const res = await get(`/v1/search/rank?q=language+model${qs}`, {
        method: "POST",
        body: JSON.stringify({
          v: 1,
          lex: null,
          dense: [1, 2, 3],
          dense_scores: [0.5, 0.4, 0.3],
          delta_dense,
        }),
      });
      expect(res.status).toBe(200);
      return ((await res.json()) as { results: { is_new: boolean; card: unknown }[] }).results;
    };
    expect((await rank(""))[0]).toMatchObject({
      is_new: true,
      card: { title: "Quorbatic study 5", url: "https://arxiv.org/abs/2612.10005" },
    });
    // Filters apply to new papers too.
    expect((await rank("&year_max=2025")).some((r) => r.is_new)).toBe(false);
  });

  it("ignores a new paper that shares only one word with the query", async () => {
    await watermarkAt(NOW - DAY);
    const list = [
      { arxivId: "2612.00001", title: "Quorbatic lattices", abstract: "On retrieval." },
      { arxivId: "2612.00002", title: "Quorbatic kitchens", abstract: "On cooking." },
    ];
    await runUntilIdle(fake(serve(list)));
    const embedder: Embedder = { embed: async () => ({ ok: false, reason: "budget" }) };
    const found = async (q: string) => {
      const ctx = createExecutionContext();
      const res = await createApp({ embedder: () => embedder }).fetch(
        new Request(`https://rpde.test/v1/search?q=${encodeURIComponent(q)}`),
        env,
        ctx,
      );
      await waitOnExecutionContext(ctx);
      const body = (await res.json()) as {
        results: { is_new: boolean; card: { title: string } | null }[];
      };
      return body.results.filter((r) => r.is_new).map((r) => r.card?.title);
    };
    expect(await found("what is quorbatic retrieval")).toEqual(["Quorbatic lattices"]);
    expect((await found("quorbatic")).length).toBe(2);
  });

  it("checks only the vector side's papers when the query's words are very common", async () => {
    await watermarkAt(NOW - DAY);
    const list = [
      { arxivId: "2612.00001", title: "Quorbatic lattices", abstract: "On retrieval." },
      { arxivId: "2612.00002", title: "Quorbatic kitchens", abstract: "On cooking." },
      { arxivId: "2612.00003", title: "Quorbatic retrieval", abstract: "Again." },
    ];
    await runUntilIdle(fake(serve(list)));
    const plan = makePlan("quorbatic retrieval");
    const common = new Map([["quorbat", 900_000]]);
    const [first, second, third] = [1, 2, 3].map((i) => DELTA_ID_BASE + i) as [
      number,
      number,
      number,
    ];
    const search = (near: number[], f: DocFilter = { excludeRetracted: true }) =>
      searchDelta(env.DB, plan, common, 10_000, f, near);

    // Both words are needed, and the third paper, which has them, was not near the query.
    const r = await search([first, second]);
    expect(r).toMatchObject({ ids: [first], full: new Set() });
    expect(r.rowsRead).toBeLessThan(20);
    // The title counts for more than the abstract.
    expect((await search([first, second, third])).ids).toEqual([third, first]);
    expect((await search([first], { excludeRetracted: true, yearMax: 2020 })).ids).toEqual([]);
    expect((await search([])).skipped).toBe("guard");
    // A rarer query still searches every new paper.
    const rare = await searchDelta(env.DB, plan, new Map(), 10_000, { excludeRetracted: true });
    expect(rare.ids).toHaveLength(3);
    expect(rare.full).toEqual(new Set([first, third]));
  });

  it("reads the text of new papers only for the page shown, and does without on failure", async () => {
    await watermarkAt(NOW - DAY);
    await runUntilIdle(fake(serve(papers(12))));
    const embedder: Embedder = { embed: async () => ({ ok: false, reason: "budget" }) };
    const cardIds: number[][] = [];
    const search = async (over: Partial<Env>, failCards = false) => {
      const DB = new Proxy(env.DB, {
        get(db, k) {
          if (k !== "prepare") return Reflect.get(db, k);
          return (sql: string) => {
            // The ranking queries must not fetch text: that is what cost the CPU (ADR-050).
            if (!sql.includes("substr(abstract")) {
              expect(sql).not.toMatch(/abstract|authors_json/);
              return db.prepare(sql);
            }
            if (failCards) throw new Error("cards down");
            const st = db.prepare(sql);
            return {
              bind: (ids: string) => {
                cardIds.push(JSON.parse(ids) as number[]);
                return st.bind(ids);
              },
            };
          };
        },
      });
      const ctx = createExecutionContext();
      const res = await createApp({ embedder: () => embedder }).fetch(
        new Request("https://rpde.test/v1/search?q=quorbatic&size=5"),
        { ...env, DB, ...over },
        ctx,
      );
      await waitOnExecutionContext(ctx);
      expect(res.status).toBe(200);
      return (await res.json()) as {
        degraded: string[];
        results: { doc: number; is_new: boolean; card: unknown }[];
      };
    };

    const page = await search({});
    const shown = page.results.filter((r) => r.is_new).map((r) => r.doc);
    expect(shown).toHaveLength(5);
    expect(cardIds).toEqual([shown]);
    expect(page.results.every((r) => r.card !== null || !r.is_new)).toBe(true);

    const failed = await search({}, true);
    expect(failed.degraded).toContain("delta");
    expect(failed.results.some((r) => r.is_new)).toBe(false);

    // Switched off, new papers are left out and that is not a fault.
    const off = await search({ DELTA_SEARCH_ENABLED: "0" });
    expect(off.degraded).not.toContain("delta");
    expect(off.results.some((r) => r.is_new)).toBe(false);
  });

  it("refuses candidate ids outside the delta range", async () => {
    const ctx = createExecutionContext();
    const res = await createApp().fetch(
      new Request("https://rpde.test/v1/search/rank?q=x", {
        method: "POST",
        body: JSON.stringify({
          v: 1,
          lex: null,
          dense: null,
          delta_dense: { ids: [5], scores: [1] },
        }),
      }),
      env,
      ctx,
    );
    await waitOnExecutionContext(ctx);
    expect(res.status).toBe(400);
  });
});
