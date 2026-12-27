import { describe, expect, it } from "vitest";
import { percentile, type Shot, schedule, summarise } from "../scripts/load-stats.js";

const shot = (due: number, ms: number, over: Partial<Shot> = {}): Shot => ({
  due,
  end: due + ms,
  first: false,
  error: null,
  degraded: [],
  calls: [{ path: "/v1/search/rank", ok: true, ms: 50 }],
  ...over,
});

describe("load test", () => {
  it("starts searches at a fixed rate", () => {
    expect(schedule(2, 2)).toEqual([0, 500, 1000, 1500]);
  });
  it("takes percentiles by nearest rank", () => {
    const v = Array.from({ length: 100 }, (_, i) => 100 - i);
    expect(percentile(v, 0.95)).toBe(95);
    expect(percentile([], 0.5)).toBeNull();
  });
  it("counts time from when a search was due, and passes a healthy run", () => {
    const r = summarise([shot(0, 300, { first: true }), shot(500, 200), shot(1000, 400)]);
    expect(r).toMatchObject({ first_search_ms: { p95: 300 }, later_search_ms: { p95: 400 } });
    expect(r.broken).toEqual([]);
  });
  it("fails on a failed call, slow searches, slow calls, or an empty run", () => {
    const failed = shot(0, 100, { calls: [{ path: "/x", ok: false, ms: 9 }] });
    expect(summarise([failed]).broken).toEqual(["1 failed searches"]);
    expect(summarise([shot(0, 1600)]).broken).toEqual(["later searches: p95 1600 ms"]);
    const slow = shot(0, 900, { calls: [{ path: "/x", ok: true, ms: 700 }] });
    expect(summarise([slow]).broken).toEqual(["/x: p95 700 ms"]);
    expect(summarise([]).broken).toEqual(["nothing was sent"]);
  });
});
