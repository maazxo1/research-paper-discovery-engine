import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  DELTA_ID_BASE,
  DIVERSIFY_LAMBDA,
  DIVERSIFY_TOP,
  diversify,
  fuse,
  POOL,
  type PoolEntry,
  RRF_K,
} from "../src/index.js";

const entry = (id: number, score: number, pinned = false): PoolEntry => ({
  id,
  score,
  ranks: {},
  pinned,
});

describe("fuse", () => {
  it("weights each list's reciprocal ranks and records them", () => {
    const pool = fuse(
      [
        { name: "lex", ids: [1, 2, 3], weight: 1 },
        { name: "dense", ids: [3, 1], weight: 0.5 },
      ],
      [],
    );
    expect(pool.map((e) => e.id)).toEqual([1, 3, 2]);
    expect(pool[0]?.score).toBeCloseTo(1 / (RRF_K + 1) + 0.5 / (RRF_K + 2), 12);
    expect(pool[1]?.ranks).toEqual({ lex: 3, dense: 1 });
    expect(pool.every((e) => !e.pinned)).toBe(true);
  });

  it("puts pins first, in the order given, even when no list found them", () => {
    const pool = fuse([{ name: "lex", ids: [5, 6, 7], weight: 1 }], [7, 99]);
    expect(pool.map((e) => [e.id, e.pinned])).toEqual([
      [7, true],
      [99, true],
      [5, false],
      [6, false],
    ]);
    expect(pool[1]?.score).toBe(0);
    expect(pool[0]?.ranks).toEqual({ lex: 3 });
  });

  it("caps the pool", () => {
    const ids = Array.from({ length: 500 }, (_, i) => i);
    expect(fuse([{ name: "lex", ids, weight: 1 }], [])).toHaveLength(POOL);
  });
});

describe("diversify", () => {
  // Clusters of ten docs: 0–9, 10–19, 20–29, …
  const firstDoc = Uint32Array.from({ length: 50 }, (_, i) => i * 10);

  it("lets a slightly weaker paper from a new cluster pass a crowded one", () => {
    const pool = [entry(0, 1), entry(1, 0.99), entry(2, 0.98), entry(10, 0.9)];
    // 0.99 × λ = 0.8415 < 0.9: the cluster-1 paper moves up to second place.
    expect(0.99 * DIVERSIFY_LAMBDA).toBeLessThan(0.9);
    expect(diversify(pool, firstDoc).map((e) => e.id)).toEqual([0, 10, 1, 2]);
  });

  it("never moves pins and never penalises new papers", () => {
    // As fuse() returns them: pins at the head. (A pin counts towards its own cluster; 45
    // is alone in cluster 4, so it does not push doc 0 down.)
    const pool = [
      entry(45, 0, true),
      entry(0, 1),
      entry(1, 0.99),
      entry(DELTA_ID_BASE + 1, 0.95),
      entry(DELTA_ID_BASE + 2, 0.94),
    ];
    expect(diversify(pool, firstDoc).map((e) => e.id)).toEqual([
      45,
      0,
      DELTA_ID_BASE + 1,
      DELTA_ID_BASE + 2,
      1,
    ]);
  });

  it("is a permutation that only reorders the first page", () =>
    fc.assert(
      fc.property(
        fc.uniqueArray(fc.integer({ min: 0, max: 499 }), { minLength: 1, maxLength: 80 }),
        (ids) => {
          const pool = ids.map((id, i) => entry(id, 1 - i / 100));
          const out = diversify(pool, firstDoc);
          expect([...out.map((e) => e.id)].sort((a, b) => a - b)).toEqual(
            [...ids].sort((a, b) => a - b),
          );
          // Beyond the first page the fused order is kept.
          const tailIn = pool.filter((e) => !out.slice(0, DIVERSIFY_TOP).includes(e));
          expect(out.slice(DIVERSIFY_TOP)).toEqual(tailIn);
        },
      ),
    ));

  it("keeps the fused order when every paper is in its own cluster", () => {
    const pool = Array.from({ length: 30 }, (_, i) => entry(i * 10, 1 - i / 100));
    expect(diversify(pool, firstDoc)).toEqual(pool);
  });
});
