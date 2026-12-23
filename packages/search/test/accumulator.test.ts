import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import { Accumulator, AccumulatorPool } from "../src/index.js";

/** A random accumulation: docs 0..299 with integer impacts, some docs hit several times. */
const adds = fc.array(
  fc.record({
    doc: fc.integer({ min: 0, max: 299 }),
    impact: fc.integer({ min: 1, max: 255 }),
    title: fc.boolean(),
  }),
  { maxLength: 400 },
);

function fill(list: { doc: number; impact: number; title: boolean }[]): Accumulator {
  const acc = new Accumulator(12);
  for (const a of list) acc.add(a.doc, a.impact, a.title);
  return acc;
}

/** Reference: every accepted (doc, score, hits), sorted by score desc then doc asc. */
function reference(acc: Accumulator, accept: (d: number) => boolean) {
  const all: { doc: number; score: number; hits: number }[] = [];
  acc.forEach((doc, score, hits) => {
    if (accept(doc)) all.push({ doc, score, hits });
  });
  return all.sort((a, b) => b.score - a.score || a.doc - b.doc);
}

describe("Accumulator rank statistics", () => {
  it("rankScores equals the sorted accepted scores", () => {
    fc.assert(
      fc.property(
        adds,
        fc.integer({ min: 1, max: 50 }),
        fc.integer({ min: 1, max: 5 }),
        (l, k, m) => {
          const acc = fill(l);
          const accept = (d: number) => d % m !== 0;
          const ref = reference(acc, accept);
          const r = acc.rankScores(k, accept);
          expect(r.at).toBe(ref[k - 1]?.score ?? Number.NEGATIVE_INFINITY);
          expect(r.next).toBe(ref[k]?.score ?? Number.NEGATIVE_INFINITY);
        },
      ),
    );
  });

  it("topK equals the reference order, ties by ascending doc id", () => {
    fc.assert(
      fc.property(adds, fc.integer({ min: 0, max: 50 }), (l, k) => {
        const acc = fill(l);
        const ref = reference(acc, () => true).slice(0, k);
        const r = acc.topK(k);
        expect([...r.ids]).toEqual(ref.map((x) => x.doc));
        expect([...r.scores]).toEqual(ref.map((x) => x.score));
        expect([...r.titleHits]).toEqual(ref.map((x) => x.hits));
      }),
    );
  });

  it("maxScore tracks the best score and reset clears it", () => {
    fc.assert(
      fc.property(adds, (l) => {
        const acc = fill(l);
        const ref = reference(acc, () => true);
        expect(acc.maxScore).toBe(ref[0]?.score ?? 0);
        acc.reset();
        expect(acc.maxScore).toBe(0);
        expect(acc.size).toBe(0);
        expect(acc.topK(10).ids.length).toBe(0);
      }),
    );
  });
});

describe("AccumulatorPool", () => {
  it("hands out distinct accumulators while in use and reuses released ones", () => {
    const pool = new AccumulatorPool(8, 1);
    const a = pool.acquire();
    const b = pool.acquire();
    expect(a).not.toBe(b);
    pool.release(a);
    pool.release(b); // over maxIdle: dropped
    expect(pool.acquire()).toBe(a);
    expect(pool.acquire()).not.toBe(b);
  });
});
