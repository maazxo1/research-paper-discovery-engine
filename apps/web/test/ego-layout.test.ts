import type { EgoGraph, PaperSummary } from "@rpde/index-access";
import { describe, expect, it } from "vitest";
import {
  layoutEgo,
  MARGIN,
  nodeAt,
  primaryRole,
  radius,
  yearTicks,
} from "../src/lib/ego-layout.js";

const paper = (doc: number, year: number | null, cites = 10): PaperSummary => ({
  key: `oa:W${doc}`,
  title: `Paper ${doc}`,
  authors: [],
  nAuthors: 0,
  venue: "",
  year,
  cites,
  openAccess: false,
  retracted: false,
  preprint: false,
});

/** A center from 2015, 30 references from 2000–2014, 30 citers from 2016–2024, 5 similar. */
function graph(): EgoGraph {
  const nodes: EgoGraph["nodes"][number][] = [
    { doc: 0, roles: ["center"], paper: paper(0, 2015, 500) },
  ];
  const edges: EgoGraph["edges"][number][] = [];
  for (let i = 1; i <= 30; i++) {
    nodes.push({ doc: i, roles: ["reference"], paper: paper(i, 2000 + (i % 15), i * 7) });
    edges.push({ from: 0, to: i, kind: "cites" });
  }
  for (let i = 31; i <= 60; i++) {
    nodes.push({ doc: i, roles: ["citation"], paper: paper(i, 2016 + (i % 9), i) });
    edges.push({ from: i, to: 0, kind: "cites" });
    if (i > 31) edges.push({ from: i, to: i - 1, kind: "cites" });
  }
  for (let i = 61; i <= 65; i++) {
    nodes.push({ doc: i, roles: ["similar"], paper: paper(i, null) });
    edges.push({ from: 0, to: i, kind: "similar" });
  }
  return {
    center: 0,
    nodes,
    edges,
    totals: { references: 30, citations: 30, similar: 5 },
    edgesPartial: false,
  };
}

const opts = { width: 900, height: 540, yieldFn: async () => {} };

describe("citation map layout", () => {
  it("is deterministic and keeps every node inside the canvas", async () => {
    const a = await layoutEgo(graph(), opts);
    const b = await layoutEgo(graph(), opts);
    expect(a.nodes.map((n) => [n.x, n.y])).toEqual(b.nodes.map((n) => [n.x, n.y]));
    for (const n of a.nodes) {
      expect(n.x - n.r).toBeGreaterThanOrEqual(0);
      expect(n.x + n.r).toBeLessThanOrEqual(opts.width);
      expect(n.y - n.r).toBeGreaterThanOrEqual(MARGIN.top);
      expect(n.y + n.r).toBeLessThanOrEqual(opts.height - MARGIN.bottom);
    }
    expect(a.edges).toHaveLength(graph().edges.length);
  });

  it("places papers by year: references left of the paper, citing work right of it", async () => {
    const l = await layoutEgo(graph(), opts);
    const center = l.nodes.find((n) => n.role === "center");
    expect(center?.x).toBeCloseTo(l.yearX(2015), 5); // pinned to its year
    const mean = (role: string) => {
      const xs = l.nodes.filter((n) => n.role === role).map((n) => n.x);
      return xs.reduce((s, x) => s + x, 0) / xs.length;
    };
    expect(mean("reference")).toBeLessThan(center?.x as number);
    expect(mean("citation")).toBeGreaterThan(center?.x as number);
    expect(l.years).toEqual([2000, 2024]);
    // And by relationship: citing papers above the paper, references below it.
    const meanY = (role: string) => {
      const ys = l.nodes.filter((n) => n.role === role).map((n) => n.y);
      return ys.reduce((s, y) => s + y, 0) / ys.length;
    };
    expect(meanY("citation")).toBeLessThan(center?.y as number);
    expect(meanY("reference")).toBeGreaterThan(center?.y as number);
  });

  it("yields between chunks of ticks", async () => {
    let yields = 0;
    await layoutEgo(graph(), {
      ...opts,
      ticks: 100,
      chunk: 30,
      yieldFn: async () => void yields++,
    });
    expect(yields).toBe(3); // 30, 60, 90 | 100: no yield after the last chunk
  });

  it("finds the node under a point, with a small touch margin", async () => {
    const l = await layoutEgo(graph(), opts);
    const c = l.nodes[0];
    if (c === undefined) throw new Error("no nodes");
    expect(nodeAt(l, c.x, c.y)?.doc).toBe(0);
    expect(nodeAt(l, c.x + c.r + 3, c.y)?.doc).toBe(0);
    expect(nodeAt(l, -100, -100)).toBeNull();
  });

  it("draws a paper with several roles as its most specific one", () => {
    expect(primaryRole(["reference", "similar"])).toBe("similar");
    expect(primaryRole(["citation", "reference"])).toBe("citation");
    expect(radius("center", 0)).toBeGreaterThan(radius("citation", 1e6));
    expect(radius("citation", 1000)).toBeGreaterThan(radius("citation", 10));
  });

  it("picks round year ticks", () => {
    expect(yearTicks([2000, 2024])).toEqual([2000, 2005, 2010, 2015, 2020]);
    expect(yearTicks([2019, 2023])).toEqual([2019, 2020, 2021, 2022, 2023]);
    expect(yearTicks([2020, 2020])).toEqual([2020]);
    expect(yearTicks(null)).toEqual([]);
  });
});
