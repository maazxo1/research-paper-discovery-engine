import { describe, expect, it } from "vitest";
import { cpuGate, type VersionRun } from "../src/cpu-gate.js";
import { dist } from "../src/json-stream.js";

const run = (rank: number[], over: Partial<VersionRun> = {}): VersionRun => ({
  cpu: { rank: dist(rank) },
  stopped: 0,
  failedSearches: 0,
  ...over,
});
/** `n` requests of `typical` ms, the last `high` of them `ms`. */
const cpu = (n: number, typical: number, high = 0, ms = 0) =>
  Array.from({ length: n }, (_, i) => (i < n - high ? typical : ms));

describe("the CPU pass rule (ADR-055)", () => {
  it("accepts rare requests over 10 ms, which Cloudflare allows", () => {
    expect(cpuGate(run(cpu(400, 3, 8, 20)), run(cpu(400, 3))).pass).toBe(true);
  });
  it("refuses a version that is often over", () => {
    expect(cpuGate(run(cpu(400, 3, 60, 12)), run(cpu(400, 3, 60, 12))).pass).toBe(false);
  });
  it("refuses a high median even when the live version is as slow", () => {
    expect(cpuGate(run(cpu(400, 6)), run(cpu(400, 6))).pass).toBe(false);
  });
  it("refuses a version slower than the live one by more than rounding", () => {
    expect(cpuGate(run(cpu(400, 4)), run(cpu(400, 3))).pass).toBe(true);
    expect(cpuGate(run(cpu(400, 5)), run(cpu(400, 3))).pass).toBe(false);
  });
  it("refuses any stopped request or failed search", () => {
    const live = run(cpu(400, 3));
    expect(cpuGate(run(cpu(400, 3), { stopped: 1 }), live).pass).toBe(false);
    expect(cpuGate(run(cpu(400, 3), { failedSearches: 1 }), live).pass).toBe(false);
  });
  it("judges a trial at full traffic without a second version", () => {
    expect(cpuGate(run(cpu(300, 5)), null)).toMatchObject({ pass: true, broken: false });
    expect(cpuGate(run(cpu(300, 6)), null)).toMatchObject({ pass: false, broken: true });
    expect(cpuGate(run(cpu(300, 3, 40, 10)), null)).toMatchObject({ pass: false, broken: true });
    expect(cpuGate(run([]), null)).toMatchObject({ pass: false, broken: true });
  });
  it("tells too little data from a broken limit", () => {
    expect(cpuGate(run(cpu(100, 3)), null)).toMatchObject({ pass: false, broken: false });
    expect(cpuGate(run(cpu(100, 3), { stopped: 1 }), null)).toMatchObject({ broken: true });
  });
  it("refuses too few reported requests, of either version", () => {
    expect(cpuGate(run(cpu(299, 3)), run(cpu(400, 3))).pass).toBe(false);
    expect(cpuGate(run(cpu(400, 3)), run(cpu(10, 3))).pass).toBe(false);
    expect(cpuGate(run(cpu(400, 3)), run([])).pass).toBe(false);
  });
});
