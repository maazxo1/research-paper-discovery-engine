import { describe, expect, it } from "vitest";
import { harvestState, type SiteStatus } from "../src/lib/status-api.js";

const NOW = "2026-12-26T12:00:00Z";
const status = (harvest: Partial<SiteStatus["harvest"]>): SiteStatus => ({
  now: NOW,
  index: null,
  budgets: {},
  new_papers: { waiting: 0, searchable_by_meaning: 0 },
  harvest: {
    paused: false,
    embedding_paused: false,
    collected_to: "2026-12-26T02:00:00Z",
    last_step_at: "2026-12-26T02:20:00Z",
    sweep: null,
    ...harvest,
  },
  last_merge: null,
});
const sweep = { from: "a", to: "b", position: 100, failures: 0 };

describe("harvestState", () => {
  it("is fine after today's collection, and late after 36 hours", () => {
    expect(harvestState(status({})).ok).toBe(true);
    expect(harvestState(status({ collected_to: "2026-12-25T00:01:00Z" })).ok).toBe(true);
    expect(harvestState(status({ collected_to: "2026-12-24T23:59:00Z" }))).toMatchObject({
      ok: false,
      text: expect.stringContaining("Late"),
    });
  });

  it("accepts an old date while a long collection is moving, not when it has stopped", () => {
    const old = { collected_to: "2026-11-28T00:00:00Z", sweep };
    expect(harvestState(status({ ...old, last_step_at: "2026-12-26T11:58:00Z" })).ok).toBe(true);
    expect(harvestState(status({ ...old, last_step_at: "2026-12-26T09:00:00Z" })).ok).toBe(false);
  });

  it("names refusals, a pause and a site that never collected", () => {
    const refused = { sweep: { ...sweep, failures: 4 }, last_step_at: "2026-12-26T11:58:00Z" };
    expect(harvestState(status(refused)).text).toContain("refused the last 4");
    expect(harvestState(status({ paused: true })).ok).toBe(false);
    expect(harvestState(status({ collected_to: null })).text).toBe("Has not run yet.");
  });
});
