import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import featuresJson from "../features.json" with { type: "json" };
import {
  blendOrder,
  boostScores,
  contributions,
  extractFeatures,
  F,
  FEATURES,
  type FlatForest,
  featureMatrix,
  fromLightGbmDump,
  idfMax,
  type LightGbmDump,
  MissingType,
  N_FEATURES,
  predict,
  predictBatch,
  priorLevel,
  rrf,
  type StaticFeatureSource,
  TopK,
  WorkGovernor,
  zScores,
} from "../src/index.js";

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

/** Tree: x0 <= 0.5 ? (x1 <= 2 ? 1 : 2) : 3. x0 is NaN-missing (default right); x1 Zero-missing
 * (default left). Internal values are the subtree means LightGBM would record. */
const forest: FlatForest = {
  nFeatures: 2,
  roots: Int32Array.from([0]),
  feature: Int16Array.from([0, 1, -1, -1, -1]),
  threshold: Float64Array.from([0.5, 2, 0, 0, 0]),
  left: Int32Array.from([1, 2, 0, 0, 0]),
  right: Int32Array.from([4, 3, 0, 0, 0]),
  defaultLeft: Uint8Array.from([0, 1, 0, 0, 0]),
  missing: Uint8Array.from([MissingType.nan, MissingType.zero, 0, 0, 0]),
  value: Float64Array.from([2, 1.5, 1, 2, 3]),
};

describe("GBDT (LightGBM semantics)", () => {
  it("follows splits and missing-value directions", () => {
    expect(predict(forest, [0.1, 1])).toBe(1);
    expect(predict(forest, [0.1, 5])).toBe(2);
    expect(predict(forest, [0.9, 0])).toBe(3);
    expect(predict(forest, [Number.NaN, 0])).toBe(3); // NaN-missing → default right
    expect(predict(forest, [0.1, 0])).toBe(1); // Zero-missing: 0 → default left
    expect(predict(forest, [0.1, Number.NaN])).toBe(1); // NaN on a Zero node → 0 → default
  });

  it("treats NaN as 0 on a node without missing values", () => {
    const f: FlatForest = { ...forest, missing: Uint8Array.from([0, 0, 0, 0, 0]) };
    expect(predict(f, [Number.NaN, 5])).toBe(2); // NaN → 0 ≤ 0.5 → left; 5 > 2 → right
  });

  it("batch scoring matches single scoring and counts visited nodes", () => {
    const xs = Float64Array.from([0.1, 1, 0.9, 0]);
    const out = new Float64Array(2);
    const visited = predictBatch(forest, xs, 2, out);
    expect(Array.from(out)).toEqual([1, 3]);
    expect(visited).toBe(3);
  });

  it("batch scoring equals single scoring for every kind of split and value", () => {
    const value = fc.oneof(
      fc.double({ noNaN: false }),
      fc.constantFrom(0, -0, Number.NaN, 1e-35, -1e-35, 1e-34, 0.5, 2),
    );
    fc.assert(
      fc.property(
        fc.array(fc.tuple(value, value), { minLength: 1, maxLength: 20 }),
        fc.tuple(...[0, 1].map(() => fc.constantFrom(0, 1, 2))),
        fc.tuple(...[0, 1].map(() => fc.constantFrom(0, 1))),
        fc.constantFrom(-1, 0, 0.5),
        (rows, missing, defaults, cut) => {
          const f: FlatForest = {
            ...forest,
            missing: Uint8Array.from([...missing, 0, 0, 0]),
            defaultLeft: Uint8Array.from([...defaults, 0, 0, 0]),
            threshold: Float64Array.from([cut, 2, 0, 0, 0]),
          };
          const out = new Float64Array(rows.length);
          predictBatch(f, Float64Array.from(rows.flat()), rows.length, out);
          expect(Array.from(out)).toEqual(rows.map((r) => predict(f, r)));
        },
      ),
    );
  });

  it("contributions plus bias sum to the prediction (Saabas)", () => {
    fc.assert(
      fc.property(
        fc.oneof(fc.double({ noNaN: false }), fc.constant(0)),
        fc.oneof(fc.double({ noNaN: false }), fc.constant(0)),
        (a, b) => {
          const c = contributions(forest, [a, b]);
          const total = (c[0] as number) + (c[1] as number) + (c[2] as number);
          expect(total).toBeCloseTo(predict(forest, [a, b]), 12);
        },
      ),
    );
  });

  it("imports a LightGBM dump and rejects what it cannot score exactly", () => {
    const dump: LightGbmDump = {
      feature_names: ["a", "b"],
      tree_info: [
        {
          tree_structure: {
            split_feature: 0,
            threshold: 0.5,
            decision_type: "<=",
            default_left: false,
            missing_type: "NaN",
            internal_value: 2,
            left_child: {
              split_feature: 1,
              threshold: 2,
              decision_type: "<=",
              default_left: true,
              missing_type: "Zero",
              internal_value: 1.5,
              left_child: { leaf_value: 1 },
              right_child: { leaf_value: 2 },
            },
            right_child: { leaf_value: 3 },
          },
        },
        { tree_structure: { leaf_value: 0.25 } },
      ],
    };
    const f = fromLightGbmDump(dump);
    for (const x of [
      [0.1, 1],
      [0.1, 5],
      [0.9, 0],
      [Number.NaN, 0],
      [0.1, 0],
    ]) {
      expect(predict(f, x)).toBe(predict(forest, x) + 0.25);
    }
    const bad = JSON.parse(JSON.stringify(dump));
    bad.tree_info[0].tree_structure.decision_type = "==";
    expect(() => fromLightGbmDump(bad)).toThrow(/unsupported/);
    bad.tree_info[0].tree_structure.decision_type = "<=";
    bad.tree_info[0].tree_structure.split_feature = 7;
    expect(() => fromLightGbmDump(bad)).toThrow(RangeError);
  });
});

describe("features", () => {
  it("features.json lists FEATURES in order", () => {
    expect(featuresJson.features).toEqual([...FEATURES]);
    const json = featuresJson;
    for (const m of json.monotone_increasing) expect(FEATURES).toContain(m);
  });

  const chunk: StaticFeatureSource = {
    year: () => 2020,
    flags: () => 1 | 4 | 16,
    citesLog: () => 50,
  };
  const q = { nTerms: 4, idfMax: 3.5, queryClass: "natural" };

  it("extracts query, retrieval and static features, NaN where they do not apply", () => {
    const out = new Float64Array(N_FEATURES * 2).fill(-1);
    extractFeatures(
      out,
      0,
      q,
      {
        lexRank: 3,
        denseRank: 0,
        lexScore: 5,
        lexTop: 10,
        titleHits: 4,
        denseScore: 0,
        rrf: 0.02,
        nLists: 1,
      },
      chunk,
      0,
      2026,
    );
    expect(out[F.lex_rank]).toBe(3);
    expect(out[F.lex_score_norm]).toBe(0.5);
    expect(out[F.title_coverage]).toBe(1);
    expect(out[F.title_all]).toBe(1);
    expect(out[F.dense_rank]).toBeNaN();
    expect(out[F.dense_present]).toBe(0);
    expect(out[F.query_class]).toBe(2);
    expect(out[F.age_years]).toBe(6);
    expect([out[F.is_oa], out[F.has_abstract], out[F.survey_title], out[F.retracted]]).toEqual([
      1, 1, 1, 0,
    ]);
    // What the Worker does not load is missing, never 0.
    for (const k of [F.velocity, F.citerank_p, F.pagerank_p, F.cite_pctl_age, F.venue_prior]) {
      expect(out[k]).toBeNaN();
    }
    // No features at all: static features missing, retrieval features still there.
    extractFeatures(
      out,
      N_FEATURES,
      q,
      {
        lexRank: 0,
        denseRank: 2,
        lexScore: 0,
        lexTop: 10,
        titleHits: 0,
        denseScore: 0.7,
        rrf: 0.01,
        nLists: 1,
      },
      null,
      0,
      2026,
    );
    expect(out[N_FEATURES + F.dense_cos]).toBe(0.7);
    expect(out[N_FEATURES + F.lex_score_norm]).toBeNaN();
    for (let k = F.cites_log; k < N_FEATURES; k++) expect(out[N_FEATURES + k]).toBeNaN();
  });

  it("featureMatrix takes ranks and scores from the engines' lists, not the pool order", () => {
    const lists = {
      lex: { ids: [7, 3, 9], scores: [8, 4, 2], titleHits: [2, 1, 0] },
      dense: { ids: [3, 11], scores: [0.9, 0.8] },
    };
    const pool = rrf(
      [
        { name: "lex", ids: lists.lex.ids, weight: 1 },
        { name: "dense", ids: lists.dense.ids, weight: 1 },
      ],
      60,
    );
    const m = featureMatrix(q, lists, pool, (d) => (d === 11 ? null : { src: chunk, i: 0 }), 2026);
    expect(m.length).toBe(pool.length * N_FEATURES);
    const row = (id: number) => pool.findIndex((p) => p.id === id) * N_FEATURES;
    const r3 = row(3);
    expect([m[r3 + F.lex_rank], m[r3 + F.dense_rank], m[r3 + F.n_lists]]).toEqual([2, 1, 2]);
    expect(m[r3 + F.lex_score_norm]).toBe(0.5);
    expect(m[r3 + F.title_coverage]).toBe(0.25);
    expect(m[r3 + F.rrf]).toBeCloseTo(1 / 62 + 1 / 61);
    const r11 = row(11);
    expect(m[r11 + F.lex_present]).toBe(0);
    expect(m[r11 + F.dense_cos]).toBe(0.8);
    expect(m[r11 + F.cites_log]).toBeNaN();
    // Each row equals a direct extractFeatures call.
    const one = new Float64Array(N_FEATURES);
    extractFeatures(
      one,
      0,
      q,
      {
        lexRank: 1,
        denseRank: 0,
        lexScore: 8,
        lexTop: 8,
        titleHits: 2,
        denseScore: 0,
        rrf: 1 / 61,
        nLists: 1,
      },
      chunk,
      0,
      2026,
    );
    expect([...m.subarray(row(7), row(7) + N_FEATURES)]).toEqual([...one]);
  });

  it("idfMax ignores absent terms", () => {
    expect(idfMax(100, [10, 0, 1])).toBeCloseTo(Math.log(100));
    expect(idfMax(100, [0])).toBeNaN();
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

describe("rerank blend", () => {
  it("z-scores have mean 0 and sd 1, or are all zero without spread", () => {
    const z = zScores([1, 2, 3, 4]);
    expect(z.reduce((a, b) => a + b, 0)).toBeCloseTo(0);
    expect(Math.sqrt(z.reduce((a, b) => a + b * b, 0) / 4)).toBeCloseTo(1);
    expect([...zScores([7, 7])]).toEqual([0, 0]);
  });

  it("alpha moves the order from LTR (0) to the cross-encoder (1)", () => {
    const ce = [0.1, 0.9, 0.5];
    const ltr = [3, 1, 2];
    expect(blendOrder(ce, ltr, 0).order).toEqual([0, 2, 1]);
    expect(blendOrder(ce, ltr, 1).order).toEqual([1, 2, 0]);
    // Equal blends keep the LTR (input) order.
    expect(blendOrder([1, 1], [1, 1], 0.5).order).toEqual([0, 1]);
    // A spread at rounding level is no signal: it must not reorder anything.
    expect(blendOrder([4e-162, 0, 0], [3, 2, 1], 1).order).toEqual([0, 1, 2]);
    expect(Array.from(zScores([4e-162, 0, 0]))).toEqual([0, 0, 0]);
  });

  it("is invariant to shifting and scaling either score list", () => {
    fc.assert(
      fc.property(
        // Scores on a 0.001 grid: real spreads, not sub-ulp ones (see MIN_SPREAD).
        fc.array(
          fc.integer({ min: -5000, max: 5000 }).map((k) => k / 1000),
          { minLength: 2, maxLength: 25 },
        ),
        fc.double({ min: 0.1, max: 10, noNaN: true }),
        fc.double({ min: -10, max: 10, noNaN: true }),
        (ce, a, b) => {
          const ltr = ce.map((_, i) => ce.length - i);
          const moved = ce.map((x) => a * x + b);
          const s1 = blendOrder(ce, ltr, 0.5).scores;
          const s2 = blendOrder(moved, ltr, 0.5).scores;
          return s1.every((v, i) => Math.abs(v - (s2[i] as number)) < 1e-9);
        },
      ),
    );
  });

  it("rejects mismatched lengths and alpha outside [0, 1]", () => {
    expect(() => blendOrder([1], [1, 2])).toThrow(/one cross-encoder score/);
    expect(() => blendOrder([1], [1], 1.5)).toThrow(RangeError);
  });
});

describe("citation boost", () => {
  it("keeps the ranker's order at beta 0 and never lowers a paper for more citations", () => {
    const s = [3, 1, 2];
    const flat = boostScores(s, [15, 15, 0], 0);
    expect([...flat.keys()].sort((a, b) => (flat[b] as number) - (flat[a] as number))).toEqual([
      0, 2, 1,
    ]);
    for (let l = 0; l < 15; l++) {
      const a = boostScores(s, [0, l, 0], 2)[1] as number;
      const b = boostScores(s, [0, l + 1, 0], 2)[1] as number;
      expect(b).toBeGreaterThan(a);
      expect(b - (boostScores(s, [0, 0, 0], 2)[1] as number)).toBeLessThanOrEqual(2 + 1e-12);
    }
  });

  it("maps the 0..255 features onto 16 levels and rejects bad input", () => {
    expect([0, 8, 9, 128, 255].map(priorLevel)).toEqual([0, 0, 1, 8, 15]);
    expect(() => boostScores([1], [1, 2], 1)).toThrow(/one level per score/);
    expect(() => boostScores([1], [1], -1)).toThrow(RangeError);
  });
});
