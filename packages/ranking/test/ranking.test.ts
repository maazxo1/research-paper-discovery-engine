import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import { type FlatForest, predict, predictBatch, rrf, TopK, WorkGovernor } from "../src/index.js";

describe("TopK", () => {
  it("keeps exactly the k highest scores", () => {
    fc.assert(
      fc.property(
        fc.array(fc.float({ noNaN: true, min: -1e6, max: 1e6 }), { maxLength: 500 }),
        fc.integer({ min: 1, max: 50 }),
        (scores, k) => {
          const t = new TopK(k);
          for (const [i, s] of scores.entries()) t.push(i, s);
          const got = Array.from(t.sorted().scores);
          const want = [...scores].sort((a, b) => b - a).slice(0, k);
          expect(got).toEqual(want);
        },
      ),
    );
  });

  it("exposes a threshold only once full", () => {
    const t = new TopK(2);
    t.push(1, 5);
    expect(t.threshold).toBe(Number.NEGATIVE_INFINITY);
    t.push(2, 3);
    expect(t.threshold).toBe(3);
  });
});

describe("rrf", () => {
  it("rewards documents present in several lists", () => {
    const fused = rrf([
      { name: "lex", ids: [1, 2, 3], weight: 1 },
      { name: "dense", ids: [3, 4], weight: 1 },
    ]);
    expect(fused[0]?.id).toBe(3);
    expect(fused[0]?.ranks).toEqual({ lex: 3, dense: 1 });
  });

  it("is deterministic on ties (ascending id)", () => {
    const fused = rrf([
      { name: "a", ids: [9], weight: 1 },
      { name: "b", ids: [4], weight: 1 },
    ]);
    expect(fused.map((c) => c.id)).toEqual([4, 9]);
  });

  it("counts a duplicated id once per list", () => {
    const fused = rrf([{ name: "a", ids: [7, 7], weight: 1 }]);
    expect(fused[0]?.score).toBeCloseTo(1 / 61);
  });
});

/** Tree: x0 <= 0.5 ? (x1 <= 2 ? 1 : 2) : 3 ; NaN on x0 goes right. */
const forest: FlatForest = {
  nFeatures: 2,
  roots: Int32Array.from([0]),
  feature: Int16Array.from([0, 1, -1, -1, -1]),
  threshold: Float32Array.from([0.5, 2, 0, 0, 0]),
  left: Int32Array.from([1, 2, 0, 0, 0]),
  right: Int32Array.from([4, 3, 0, 0, 0]),
  defaultLeft: Uint8Array.from([0, 1, 0, 0, 0]),
  value: Float32Array.from([0, 0, 1, 2, 3]),
};

describe("GBDT", () => {
  it("follows splits and missing-value directions", () => {
    expect(predict(forest, Float64Array.from([0.1, 1]))).toBe(1);
    expect(predict(forest, Float64Array.from([0.1, 5]))).toBe(2);
    expect(predict(forest, Float64Array.from([0.9, 0]))).toBe(3);
    expect(predict(forest, Float64Array.from([Number.NaN, 0]))).toBe(3);
    expect(predict(forest, Float64Array.from([0.1, Number.NaN]))).toBe(1);
  });

  it("batch scoring matches single scoring and counts visited nodes", () => {
    const xs = Float64Array.from([0.1, 1, 0.9, 0]);
    const out = new Float64Array(2);
    const visited = predictBatch(forest, xs, 2, out);
    expect(Array.from(out)).toEqual([1, 3]);
    expect(visited).toBe(3);
  });
});

describe("WorkGovernor", () => {
  it("reports exhaustion after the budget", () => {
    const g = new WorkGovernor(10);
    expect(g.charge(6)).toBe(true);
    expect(g.charge(6)).toBe(false);
    expect(g.exhausted).toBe(true);
    expect(g.spent).toBe(12);
  });
});
