import { type AssetSource, HotSet, SEARCH_READ_LIMITS } from "@rpde/index-access";
import { plan } from "@rpde/query-parser";
import { beforeAll, describe, expect, it } from "vitest";
import {
  BROWSER_BUDGET,
  BROWSER_FILTERED_BUDGET,
  type RetrievalBudget,
  retrieve,
  SERVER_BUDGET,
  searchDense,
  searchLexical,
} from "../src/index.js";
import { type FixtureIndex, fixtureIndex } from "./fixture-index.js";

let fx: FixtureIndex;
let hot: HotSet;
beforeAll(async () => {
  fx = await fixtureIndex();
  hot = new HotSet(fx.handle, fx.source);
  await hot.prepare();
});

const vectorFor = (seed: number): Float32Array => {
  const v = new Float32Array(fx.handle.manifest.vector.dim);
  for (let i = 0; i < v.length; i++) v[i] = Math.sin(seed * 7.1 + i * 0.37);
  return v;
};

describe("retrieve", () => {
  it("equals running the two engines directly with the same budget", async () => {
    const p = plan("graph neural networks for molecules");
    const v = vectorFor(3);
    const r = await retrieve(fx.source, fx.handle, p, {
      budget: BROWSER_BUDGET,
      vector: Promise.resolve(v),
      centroids: async () => hot.centroids,
    });
    const lex = await searchLexical(fx.source, fx.handle, p.lexTerms, {
      k: BROWSER_BUDGET.lexK,
      workBudget: BROWSER_BUDGET.workBudget,
      maxTails: BROWSER_BUDGET.maxTails,
    });
    const dense = await searchDense(fx.source, fx.handle, hot.centroids, v, {
      top: BROWSER_BUDGET.denseTop,
      maxBytes: BROWSER_BUDGET.denseBytes,
      maxReads: BROWSER_BUDGET.waveReads - (r.lex?.stats.packReads ?? 0),
    });
    expect([...(r.lex?.ids ?? [])]).toEqual([...lex.ids]);
    expect([...(r.dense?.ids ?? [])]).toEqual([...dense.ids]);
    expect(r.degraded).toEqual([]);
    expect(r.errors).toEqual([]);
  });

  it("keeps papers with a negated word out of the vector results too", async () => {
    const run = (q: string) =>
      retrieve(fx.source, fx.handle, plan(q), {
        budget: BROWSER_BUDGET,
        vector: Promise.resolve(vectorFor(3)),
        centroids: async () => hot.centroids,
      });
    const all = await run("language models");
    const r = await run("language models -cache");
    const excluded = r.lex?.excluded ?? new Set();
    const kept = [...(all.dense?.ids ?? [])].filter((d) => !excluded.has(d));
    expect(kept.length).toBeLessThan(all.dense?.ids.length ?? 0);
    expect([...(r.dense?.ids ?? [])]).toEqual(kept);
    expect(r.dense?.scores.length).toBe(kept.length);
  });

  it("stays within each budget's reads and candidate counts", async () => {
    const budgets: RetrievalBudget[] = [BROWSER_BUDGET, BROWSER_FILTERED_BUDGET, SERVER_BUDGET];
    // The Worker pays CPU for every byte it receives, so its fallback keeps the tight limits.
    expect(SERVER_BUDGET.limits).toEqual(SEARCH_READ_LIMITS);
    expect(BROWSER_BUDGET.limits.maxReads).toBeGreaterThan(SEARCH_READ_LIMITS.maxReads);
    for (const b of budgets) {
      const r = await retrieve(fx.source, fx.handle, plan("efficient transformer attention"), {
        budget: b,
        vector: Promise.resolve(vectorFor(1)),
        centroids: async () => hot.centroids,
      });
      expect(r.reads).toBeLessThanOrEqual(b.limits.maxReads);
      expect(r.terms.length).toBeLessThanOrEqual(b.maxTerms);
      expect(r.lex?.ids.length ?? 0).toBeLessThanOrEqual(b.lexK);
      expect(r.dense?.ids.length ?? 0).toBeLessThanOrEqual(b.denseTop);
      expect(r.lex?.stats.tailReads ?? 0).toBeLessThanOrEqual(b.maxTails);
    }
  });

  it("skips dense (and never loads centroids) without a vector", async () => {
    let asked = false;
    const r = await retrieve(fx.source, fx.handle, plan("language models"), {
      budget: BROWSER_BUDGET,
      vector: Promise.resolve(null),
      centroids: async () => {
        asked = true;
        return hot.centroids;
      },
    });
    expect(r.dense).toBeNull();
    expect(r.lex).not.toBeNull();
    expect(asked).toBe(false);
  });

  it("reports the lexical result before the dense side finishes", async () => {
    let release: (v: Float32Array) => void = () => {};
    const vector = new Promise<Float32Array>((res) => {
      release = res;
    });
    const events: string[] = [];
    const done = retrieve(fx.source, fx.handle, plan("language models"), {
      budget: BROWSER_BUDGET,
      vector,
      centroids: async () => hot.centroids,
      onLexical: (lex) => events.push(lex === null ? "lex:null" : "lex"),
    }).then((r) => {
      events.push("done");
      return r;
    });
    await new Promise((r) => setTimeout(r, 20));
    expect(events).toEqual(["lex"]);
    release(vectorFor(2));
    const r = await done;
    expect(events).toEqual(["lex", "done"]);
    expect(r.dense).not.toBeNull();
  });

  it("degrades a failing engine instead of throwing", async () => {
    const broken: AssetSource = {
      get: async (path) => {
        if (path.includes("/lex/")) throw new Error("boom");
        return fx.source.get(path);
      },
    };
    const r = await retrieve(broken, fx.handle, plan("language models"), {
      budget: BROWSER_BUDGET,
      vector: Promise.resolve(vectorFor(4)),
      centroids: async () => hot.centroids,
    });
    expect(r.lex).toBeNull();
    expect(r.dense).not.toBeNull();
    expect(r.degraded).toEqual(["lexical"]);
    expect(r.errors.map((e) => e.engine)).toEqual(["lexical"]);
  });

  it("treats a failing embedding as a dense failure", async () => {
    const r = await retrieve(fx.source, fx.handle, plan("language models"), {
      budget: BROWSER_BUDGET,
      vector: Promise.reject(new Error("network")),
      centroids: async () => hot.centroids,
    });
    expect(r.dense).toBeNull();
    expect(r.degraded).toEqual(["dense"]);
  });
});
