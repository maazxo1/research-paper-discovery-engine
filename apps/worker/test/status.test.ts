/** The operator's status endpoint: who may read it, and what it reports. */
import { env } from "cloudflare:test";
import { beforeEach, describe, expect, it } from "vitest";
import { budget } from "../src/budget.js";
import { createApp } from "../src/index.js";

const TOKEN = "status-token-for-tests-0123456789";
const get = (token: string | null, secret: string | undefined = TOKEN) =>
  createApp().request(
    "/v1/admin/status",
    { headers: token === null ? {} : { authorization: `Bearer ${token}` } },
    { ...env, ADMIN_TOKEN: secret },
  );

beforeEach(async () => {
  await env.DB.batch([
    env.DB.prepare("DELETE FROM ingest_state"),
    env.DB.prepare("DELETE FROM compaction_log"),
    env.DB.prepare("DELETE FROM delta_vec_pack"),
    env.DB.prepare("UPDATE delta_stats SET v = 0 WHERE k = 'n_papers'"),
  ]);
});

describe("GET /v1/admin/status", () => {
  it("is absent until a long enough token is configured", async () => {
    // `undefined` as an argument would select the default, so the secret is removed here.
    const { ADMIN_TOKEN: _, ...without } = { ...env, ADMIN_TOKEN: "" };
    const headers = { authorization: `Bearer ${TOKEN}` };
    const unset = await createApp().request("/v1/admin/status", { headers }, without);
    expect(unset.status).toBe(404);
    expect((await get("short", "short")).status).toBe(404);
    expect((await get("", "")).status).toBe(404);
  });

  it("refuses a missing or wrong token", async () => {
    for (const t of [null, "wrong", `${TOKEN}x`, TOKEN.slice(0, -1)]) {
      const res = await get(t);
      expect(res.status, String(t)).toBe(401);
      expect(JSON.stringify(await res.json())).not.toContain(TOKEN);
    }
  });

  it("reports a site where nothing has been collected yet", async () => {
    const res = await get(TOKEN);
    expect(res.status).toBe(200);
    expect(res.headers.get("cache-control")).toBe("no-store");
    expect(await res.json()).toMatchObject({
      index: { version: 1, papers: 600 },
      new_papers: { waiting: 0, searchable_by_meaning: 0 },
      harvest: { paused: false, collected_to: null, last_step_at: null, sweep: null },
      last_merge: null,
    });
  });

  it("reports budgets, the running sweep and the last merge", async () => {
    const sweep = { from: "2026-12-19", to: "2026-12-26", start: 200, fails: 3 };
    await env.DB.batch([
      env.DB.prepare("UPDATE delta_stats SET v = 70 WHERE k = 'n_papers'"),
      env.DB.prepare("INSERT INTO delta_vec_pack VALUES (0, 50, 'm', ''), (1, 14, 'm', '')"),
      env.DB.prepare("INSERT INTO ingest_state VALUES ('arxiv', 'W', ?1, 'U')").bind(
        JSON.stringify(sweep),
      ),
      env.DB.prepare("INSERT INTO compaction_log VALUES (2, 9, 'A'), (3, 12, 'B')"),
    ]);
    const before = (await budget(env).snapshot()).embed_query.used;
    await budget(env).reserve("embed_query", 2);
    const body = (await (await get(TOKEN)).json()) as {
      budgets: Record<string, { used: number; cap: number }>;
    };
    expect(body).toMatchObject({
      new_papers: { waiting: 70, searchable_by_meaning: 64 },
      harvest: {
        collected_to: "W",
        last_step_at: "U",
        sweep: { from: sweep.from, to: sweep.to, position: 200, failures: 3 },
      },
      last_merge: { index_version: 3, at: "B" },
    });
    expect(body.budgets.embed_query?.used).toBeCloseTo(before + 2);
    expect(body.budgets.rerank?.cap).toBe(2800);
  });
});

describe("GET /v1/health", () => {
  it("says how far the daily collection has come", async () => {
    await env.DB.prepare(
      "INSERT INTO ingest_state VALUES ('arxiv', '2026-12-26T02:00:00Z', NULL, 'U')",
    ).run();
    const res = await createApp().request("/v1/health", {}, env);
    expect(await res.json()).toMatchObject({ delta_collected_to: "2026-12-26T02:00:00Z" });
  });
});
