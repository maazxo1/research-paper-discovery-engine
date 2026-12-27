import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { HotSet, type IndexHandle, memorySource } from "@rpde/index-access";
import {
  type Centroids,
  CODE_BYTES,
  clusterFileBytes,
  paths,
  writeCluster,
} from "@rpde/index-format";
import * as fc from "fast-check";
import { beforeAll, describe, expect, it } from "vitest";
import { CodeScorer, centroidScores, chooseProbes, searchDense } from "../src/index.js";
import { type FixtureIndex, fixtureIndex } from "./fixture-index.js";

// ---- the parity fixture written by pipeline/tests/ivf_parity.py ----------------------------

interface ParityQuery {
  q_f32: string;
  probe_order: number[];
  probe_scores: number[];
  top_ids: number[];
  top_scores: number[];
}
interface Parity {
  n: number;
  dim: number;
  nprobe: number;
  top: number;
  centroids_i8: string;
  centroids_scale: number[];
  first_doc: number[];
  codes: string;
  queries: ParityQuery[];
}

const PARITY = JSON.parse(
  readFileSync(
    fileURLToPath(new URL("../../../pipeline/tests/fixtures/ivf-parity.json", import.meta.url)),
    "utf8",
  ),
) as Parity;
const b64 = (s: string): Uint8Array => new Uint8Array(Buffer.from(s, "base64"));
const f32 = (s: string): Float32Array => {
  const b = b64(s);
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};

const parityCents: Centroids = (() => {
  const c = b64(PARITY.centroids_i8);
  return {
    k: PARITY.first_doc.length - 1,
    dim: PARITY.dim,
    scale: Float32Array.from(PARITY.centroids_scale),
    c: new Int8Array(c.buffer, c.byteOffset, c.byteLength),
    firstDoc: Uint32Array.from(PARITY.first_doc),
  };
})();
const parityCodes = b64(PARITY.codes);
const paritySource = memorySource(
  Array.from({ length: parityCents.k }, (_, c) => ({
    path: paths.cluster(1, c),
    bytes: writeCluster(
      parityCodes.subarray(
        (parityCents.firstDoc[c] as number) * CODE_BYTES,
        (parityCents.firstDoc[c + 1] as number) * CODE_BYTES,
      ),
    ),
  })),
);
/** Just what searchDense reads from a handle. */
const parityHandle = {
  v: 1,
  manifest: { vector: { nprobe_default: PARITY.nprobe, nprobe_max: PARITY.nprobe } },
} as unknown as IndexHandle;

/** Naive reference: Σ q[i] over set bits, bit i = (byte[i >> 3] >> (i & 7)) & 1. */
function naiveScore(codes: Uint8Array, at: number, q: Float32Array): number {
  let s = 0;
  for (let i = 0; i < CODE_BYTES * 8; i++) {
    if (((codes[at + (i >> 3)] as number) >> (i & 7)) & 1) s += q[i] as number;
  }
  return s;
}

describe("dense parity with the pipeline (ivf_search)", () => {
  it("probes clusters in the same order with the same scores", () => {
    for (const pq of PARITY.queries) {
      const q = f32(pq.q_f32);
      const plan = chooseProbes(parityCents, q, {
        minProbes: 12,
        maxProbes: 12,
        maxReads: 12,
        maxBytes: Number.POSITIVE_INFINITY,
      });
      expect(plan.clusters).toEqual(pq.probe_order);
      const scores = centroidScores(parityCents, q);
      for (const [i, c] of pq.probe_order.entries()) {
        expect(scores[c]).toBeCloseTo(pq.probe_scores[i] as number, 9);
      }
    }
  });

  it("returns the same top results with the same scores", async () => {
    for (const pq of PARITY.queries) {
      const got = await searchDense(paritySource, parityHandle, parityCents, f32(pq.q_f32), {
        top: PARITY.top,
      });
      expect(got.stats.probes).toBe(PARITY.nprobe);
      expect([...got.ids]).toEqual(pq.top_ids);
      for (const [i, s] of got.scores.entries()) {
        expect(s).toBeCloseTo(pq.top_scores[i] as number, 9);
      }
    }
  });
});

describe("CodeScorer", () => {
  it("equals the bit-by-bit sum for any query and code", () => {
    fc.assert(
      fc.property(
        fc.uint8Array({ minLength: CODE_BYTES * 3, maxLength: CODE_BYTES * 3 }),
        fc.float32Array({
          minLength: 1024,
          maxLength: 1024,
          noNaN: true,
          noDefaultInfinity: true,
          min: -4,
          max: 4,
        }),
        (codes, q) => {
          const s = new CodeScorer(q);
          for (let d = 0; d < 3; d++) {
            const want = naiveScore(codes, d * CODE_BYTES, q);
            expect(Math.abs(s.score(codes, d * CODE_BYTES) - want)).toBeLessThan(1e-9);
          }
        },
      ),
      { numRuns: 60 },
    );
  });

  it("rejects a query of the wrong dimension", () => {
    expect(() => new CodeScorer(new Float32Array(512))).toThrow(RangeError);
    expect(() => centroidScores(parityCents, new Float32Array(16))).toThrow(RangeError);
  });
});

describe("probe budgets", () => {
  const q = f32((PARITY.queries[0] as ParityQuery).q_f32);
  const order = (PARITY.queries[0] as ParityQuery).probe_order;
  const size = (c: number): number =>
    clusterFileBytes((parityCents.firstDoc[c + 1] as number) - (parityCents.firstDoc[c] as number));

  it("never exceeds the read cap, even below minProbes", () => {
    const p = chooseProbes(parityCents, q, {
      minProbes: 8,
      maxProbes: 12,
      maxReads: 3,
      maxBytes: Number.POSITIVE_INFINITY,
    });
    expect(p.clusters).toEqual(order.slice(0, 3));
  });

  it("always takes minProbes, then adds probes only while bytes allow", () => {
    const first4 = order.slice(0, 4).reduce((s, c) => s + size(c), 0);
    const p = chooseProbes(parityCents, q, {
      minProbes: 4,
      maxProbes: 12,
      maxReads: 12,
      maxBytes: first4 + size(order[4] as number), // room for exactly one more
    });
    expect(p.clusters).toEqual(order.slice(0, 5));
    expect(p.bytes).toBe(first4 + size(order[4] as number));
    const tight = chooseProbes(parityCents, q, {
      minProbes: 4,
      maxProbes: 12,
      maxReads: 12,
      maxBytes: 1, // below even the minimum: the minimum still holds
    });
    expect(tight.clusters).toEqual(order.slice(0, 4));
  });

  it("opens a cluster past the minimum only while it is close enough to the nearest", () => {
    const open = { minProbes: 2, maxProbes: 12, maxReads: 12, maxBytes: 1e9 };
    const cents = { ...parityCents, scale: parityCents.scale.map((x) => x / 4) };
    const s = centroidScores(cents, q);
    const far = [...s].sort((a, b) => b - a).map((x) => 1 - x);
    // Just enough slack to reach the fifth cluster and no further.
    const slack = ((far[4] as number) + 1e-9) / (far[0] as number) - 1;
    expect(chooseProbes(cents, q, { ...open, slack }).clusters).toEqual(order.slice(0, 5));
    expect(chooseProbes(cents, q, { ...open, slack: 0 }).clusters).toEqual(order.slice(0, 2));
    expect(chooseProbes(cents, q, open).clusters).toEqual(order.slice(0, 12));
    expect(chooseProbes(cents, q, { ...open, slack: 1e6 }).clusters).toHaveLength(12);
  });
});

describe("searchDense", () => {
  const q = f32((PARITY.queries[1] as ParityQuery).q_f32);

  it("applies the accept filter before ranking", async () => {
    const got = await searchDense(paritySource, parityHandle, parityCents, q, {
      top: 50,
      accept: (d) => d % 2 === 0,
    });
    expect(got.ids.length).toBeGreaterThan(0);
    for (const d of got.ids) expect(d % 2).toBe(0);
  });

  it("skips missing cluster files and counts them", async () => {
    const got = await searchDense({ get: async () => null }, parityHandle, parityCents, q);
    expect(got.ids.length).toBe(0);
    expect(got.stats.missing).toBe(PARITY.nprobe);
  });

  it("rejects a cluster file whose size disagrees with the centroids", async () => {
    const wrong = memorySource(
      Array.from({ length: parityCents.k }, (_, c) => ({
        path: paths.cluster(1, c),
        bytes: writeCluster(new Uint8Array(CODE_BYTES)),
      })),
    );
    await expect(searchDense(wrong, parityHandle, parityCents, q)).rejects.toThrow(/holds 1 docs/);
  });
});

describe("searchDense on a built index", () => {
  let fx: FixtureIndex;
  let cents: Centroids;
  beforeAll(async () => {
    fx = await fixtureIndex();
    const hot = new HotSet(fx.handle, fx.source);
    await hot.prepare();
    cents = hot.centroids;
  });

  it("probing every cluster equals brute force over all codes", async () => {
    const codes = fx.corpus.arrays.codes;
    const q = Float32Array.from({ length: 1024 }, (_, i) => Math.sin(i * 0.37) + 0.1);
    const got = await searchDense(fx.source, fx.handle, cents, q, {
      minProbes: cents.k,
      maxProbes: cents.k,
      maxReads: cents.k,
      top: 25,
    });
    const all = Array.from({ length: fx.corpus.docs.length }, (_, d) => ({
      d,
      s: naiveScore(codes, d * CODE_BYTES, q),
    })).sort((a, b) => b.s - a.s || a.d - b.d);
    expect([...got.ids]).toEqual(all.slice(0, 25).map((x) => x.d));
    expect(got.stats.candidates).toBe(fx.corpus.docs.length);
  });

  it("uses the manifest's probe defaults", async () => {
    const q = Float32Array.from({ length: 1024 }, (_, i) => Math.cos(i));
    const got = await searchDense(fx.source, fx.handle, cents, q);
    expect(got.stats.probes).toBe(Math.min(cents.k, fx.handle.manifest.vector.nprobe_max));
  });
});
