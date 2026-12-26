import { describe, expect, it } from "vitest";
import {
  CASES,
  type CanaryResult,
  MAX_DEGRADED,
  problems,
  rankOf,
} from "../scripts/canary-cases.js";

const NOW = Date.parse("2026-12-26T06:00:00Z");
const FRESH = "2026-12-26T02:00:00Z";
const good = (): CanaryResult[] =>
  CASES.map((c) => ({ case: c, titles: [c.title], degraded: [], ms: 900, error: null }));
const change = (n: number, patch: Partial<CanaryResult>) =>
  good().map((r, i) => (i < n ? { ...r, ...patch } : r));

describe("the daily check's verdict", () => {
  it("has 20 different searches", () => {
    expect(new Set(CASES.map((c) => c.q)).size).toBe(20);
  });

  it("compares titles without case and punctuation", () => {
    const [c] = CASES;
    if (c === undefined) throw new Error("no cases");
    const r = { case: c, titles: ["Other", "ATTENTION is all you need."], degraded: [], ms: 1 };
    expect(rankOf({ ...r, error: null })).toBe(2);
    expect(rankOf({ ...r, titles: ["Other"], error: null })).toBeNull();
  });

  it("passes a healthy site, one missed paper included", () => {
    expect(problems(good(), FRESH, NOW)).toEqual([]);
    expect(problems(good(), null, NOW)).toEqual([]);
    expect(problems(change(1, { titles: [] }), FRESH, NOW)).toEqual([]);
  });

  it("reports a model that stopped answering", () => {
    expect(problems(good(), FRESH, NOW, { embedded: true, reranked: true })).toEqual([]);
    expect(problems(good(), FRESH, NOW, { embedded: false, reranked: true })[0]).toContain(
      "embedding model",
    );
    expect(problems(good(), FRESH, NOW, { embedded: true, reranked: false })[0]).toContain(
      "reranked",
    );
  });

  it("reports lost papers, failures, missing vectors, slowness and a stuck collection", () => {
    expect(problems(change(2, { titles: ["Other"] }), FRESH, NOW)).toHaveLength(2);
    expect(problems(change(1, { error: "503" }), FRESH, NOW)[0]).toContain("503");
    const flagged = { degraded: ["dense_budget"] };
    expect(problems(change(MAX_DEGRADED, flagged), FRESH, NOW)).toEqual([]);
    expect(problems(change(MAX_DEGRADED + 1, flagged), FRESH, NOW)[0]).toContain("dense_budget");
    expect(problems(change(20, { ms: 9000 }), FRESH, NOW)[0]).toContain("9000 ms");
    expect(problems(good(), "2026-12-24T02:00:00Z", NOW)[0]).toContain("not been collected");
  });
});
