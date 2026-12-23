import { PaperReader } from "@rpde/index-access";
import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import { type CitationGraph, type CitationLinks, expandByCitations } from "../src/expand.js";
import { fixtureIndex } from "./fixture-index.js";

/** A graph from directed edges [citing, cited]; counts the reads. */
function graphOf(edges: readonly (readonly [number, number])[]) {
  const out = new Map<number, number[]>();
  const inn = new Map<number, number[]>();
  for (const [a, b] of edges) {
    out.set(a, [...(out.get(a) ?? []), b]);
    inn.set(b, [...(inn.get(b) ?? []), a]);
  }
  const reads: number[] = [];
  const graph: CitationGraph = {
    links: async (doc): Promise<CitationLinks> => {
      reads.push(doc);
      const sort = (xs: number[]) => [...new Set(xs)].sort((x, y) => x - y);
      return { out: sort(out.get(doc) ?? []), in: sort(inn.get(doc) ?? []) };
    },
  };
  return { graph, reads };
}

describe("expandByCitations", () => {
  it("keeps papers reached from two or more seeds, most seeds first", async () => {
    // Seeds 1, 2, 3. Paper 10 is cited by all three; 11 cites 1 and 2; 12 only touches 3;
    // 13 is cited by 1 and cites 2 (two seeds, two edges); seeds citing each other are skipped.
    const { graph } = graphOf([
      [1, 10],
      [2, 10],
      [3, 10],
      [11, 1],
      [11, 2],
      [3, 12],
      [1, 13],
      [13, 2],
      [1, 2],
    ]);
    const got = await expandByCitations([1, 2, 3], graph);
    expect(got).toEqual([
      { doc: 10, graph_hits: 3, edges: 3 },
      { doc: 11, graph_hits: 2, edges: 2 },
      { doc: 13, graph_hits: 2, edges: 2 },
    ]);
  });

  it("counts a paper linked both ways to one seed as one hit, two edges", async () => {
    const { graph } = graphOf([
      [1, 20],
      [20, 1],
      [2, 20],
      [2, 21],
      [21, 2],
      [3, 21],
    ]);
    const got = await expandByCitations([1, 2, 3], graph);
    // 20: seeds {1,2}, edges 3. 21: seeds {2,3}, edges 3. Tie: lower doc id first.
    expect(got).toEqual([
      { doc: 20, graph_hits: 2, edges: 3 },
      { doc: 21, graph_hits: 2, edges: 3 },
    ]);
  });

  it("reads each distinct seed once, at most maxSeeds of them, and caps the output", async () => {
    const edges: [number, number][] = [];
    for (let s = 0; s < 30; s++) for (let t = 100; t < 160; t++) edges.push([s, t]);
    const { graph, reads } = graphOf(edges);
    const seeds = [...Array.from({ length: 30 }, (_, i) => i), 0, 1, 2];
    const got = await expandByCitations(seeds, graph);
    expect(reads).toEqual(Array.from({ length: 20 }, (_, i) => i));
    expect(got).toHaveLength(40);
    expect(got[0]).toEqual({ doc: 100, graph_hits: 20, edges: 20 });
    expect(await expandByCitations([], graph)).toEqual([]);
    expect(await expandByCitations([5], graph)).toEqual([]); // one seed never reaches 2
  });

  it("matches a brute-force count on random graphs", async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.array(fc.tuple(fc.integer({ min: 0, max: 30 }), fc.integer({ min: 0, max: 30 })), {
          maxLength: 120,
        }),
        fc.uniqueArray(fc.integer({ min: 0, max: 30 }), { maxLength: 8 }),
        async (raw, seeds) => {
          const edges = raw.filter(([a, b]) => a !== b);
          const { graph } = graphOf(edges);
          const got = await expandByCitations(seeds, graph, { max: 1000 });
          const seedSet = new Set(seeds);
          const expectHits = new Map<number, Set<number>>();
          for (const [a, b] of edges) {
            for (const [s, d] of [
              [a, b],
              [b, a],
            ] as const) {
              if (seedSet.has(s) && !seedSet.has(d)) {
                expectHits.set(d, (expectHits.get(d) ?? new Set()).add(s));
              }
            }
          }
          const want = [...expectHits]
            .filter(([, s]) => s.size >= 2)
            .map(([d, s]) => [d, s.size])
            .sort((x, y) => (x[0] as number) - (y[0] as number));
          const have = got
            .map((e) => [e.doc, e.graph_hits])
            .sort((x, y) => (x[0] as number) - (y[0] as number));
          expect(have).toEqual(want);
          for (const e of got) expect(seedSet.has(e.doc)).toBe(false);
        },
      ),
    );
  });

  it("runs on the real graph blocks through PaperReader", async () => {
    const { corpus, source, handle } = await fixtureIndex();
    const graph: CitationGraph = new PaperReader(handle, source);
    // Seeds: the five most-cited papers of the fixture.
    const cited = new Map<number, number>();
    for (const d of corpus.edges.dst) cited.set(d, (cited.get(d) ?? 0) + 1);
    const seeds = [...cited]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(([d]) => d);
    const got = await expandByCitations(seeds, graph);
    const { graph: memory } = graphOf(
      Array.from(corpus.edges.src, (s, i) => [s, corpus.edges.dst[i] as number] as const),
    );
    expect(got).toEqual(await expandByCitations(seeds, memory));
    expect(got.length).toBeGreaterThan(0);
  });

  it("rejects bad options", async () => {
    const { graph } = graphOf([]);
    await expect(expandByCitations([1], graph, { minHits: 0 })).rejects.toThrow(RangeError);
    await expect(expandByCitations([1], graph, { max: -1 })).rejects.toThrow(RangeError);
  });
});
