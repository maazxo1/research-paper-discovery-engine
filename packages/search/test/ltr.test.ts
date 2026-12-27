import type { LtrModel } from "@rpde/index-format";
import { plan } from "@rpde/query-parser";
import { featureMatrix, N_FEATURES } from "@rpde/ranking";
import { describe, expect, it } from "vitest";
import { DELTA_ID_BASE, type PoolEntry } from "../src/index.js";
import { ltrReorder, querySignals, rankPool } from "../src/ltr.js";

const entry = (id: number, pinned = false): PoolEntry => ({ id, score: 0, ranks: {}, pinned });

describe("ltrReorder", () => {
  it("sorts scored entries into their slots, keeping pins and delta papers in place", () => {
    const pool = [entry(9, true), entry(1), entry(DELTA_ID_BASE + 1), entry(2), entry(3)];
    const byId: Record<number, number> = { 1: 0.1, 2: 0.9, 3: 0.5 };
    const r = ltrReorder(
      pool,
      (e) => e.id < DELTA_ID_BASE,
      (ranked) => Float64Array.from(ranked, (e) => byId[e.id] as number),
    );
    expect(r.pool.map((e) => e.id)).toEqual([9, 2, DELTA_ID_BASE + 1, 3, 1]);
    expect(r.ranked.map((e) => e.id)).toEqual([1, 2, 3]);
    expect(pool.map((e) => e.id)).toEqual([9, 1, DELTA_ID_BASE + 1, 2, 3]); // not mutated
  });

  it("breaks ties by fused order", () => {
    const pool = [entry(5), entry(4), entry(6)];
    const r = ltrReorder(
      pool,
      () => true,
      (ranked) => new Float64Array(ranked.length),
    );
    expect(r.pool.map((e) => e.id)).toEqual([5, 4, 6]);
  });

  it("refuses a score array of the wrong length", () => {
    expect(() =>
      ltrReorder(
        [entry(1)],
        () => true,
        () => new Float64Array(2),
      ),
    ).toThrow(/one score per entry/);
  });
});

describe("querySignals", () => {
  it("uses only the searched terms and the base-index df", () => {
    const p = plan("graph neural networks molecules");
    const terms = p.lexTerms.map((t) => t.term);
    const df = new Map(terms.map((t, i) => [t, 10 ** (i + 1)]));
    const all = querySignals(p, df, 1e6, 99);
    expect(all.nTerms).toBe(terms.length);
    expect(all.idfMax).toBeCloseTo(Math.log(1e6 / 10));
    expect(all.queryClass).toBe(p.class);
    const cut = querySignals(p, df, 1e6, 1);
    expect(cut.nTerms).toBe(1);
    expect(querySignals(p, new Map(), 1e6, 99).idfMax).toBeNaN();
  });
});

describe("rankPool", () => {
  const model = {
    forest: { nFeatures: N_FEATURES, roots: new Int32Array(0) },
    meta: { asOfYear: 2026 },
  };
  const run = (prior: { beta: number; level: (d: number) => number } | null) =>
    rankPool(
      [entry(9, true), entry(1), entry(DELTA_ID_BASE + 1), entry(2), entry(3)],
      model as unknown as LtrModel, // no trees: every paper gets the same model score
      { nTerms: 1, idfMax: 1, queryClass: "keyword" },
      { lex: null, dense: null },
      () => null,
      prior,
    );

  it("adds the boost to every index paper, leaving pins and new papers in place", () => {
    const r = run({ beta: 2, level: (d) => (d === 3 ? 15 : 0) });
    expect(r.pool.map((e) => e.id)).toEqual([9, 3, DELTA_ID_BASE + 1, 1, 2]);
    expect([...r.scores]).toEqual([0, 0, 2]);
    expect([...r.model]).toEqual([0, 0, 0]);
  });

  it("keeps the model's order and scores without a boost", () => {
    const r = run(null);
    expect(r.pool.map((e) => e.id)).toEqual([9, 1, DELTA_ID_BASE + 1, 2, 3]);
    expect(r.scores).toEqual(r.model);
  });

  it("returns the features each scored paper was scored with", () => {
    const r = run(null);
    expect(r.features(2)).toEqual(
      featureMatrix(
        { nTerms: 1, idfMax: 1, queryClass: "keyword" },
        { lex: null, dense: null },
        [entry(2)],
        () => null,
        2026,
      ),
    );
    expect(r.features(9)).toBeNull(); // pinned
    expect(r.features(DELTA_ID_BASE + 1)).toBeNull();
  });
});
