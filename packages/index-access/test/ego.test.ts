import { BLOCK_DOCS } from "@rpde/index-format";
import { describe, expect, it } from "vitest";
import { EGO_CAPS, egoEdges, egoNodes, linkBlocksFor } from "../src/ego.js";

const input = {
  center: 1,
  out: [2, 3, 4],
  in: { docs: [5, 6, 3], scores: [10, 200, 50] },
  sim: [{ doc: 7 }, { doc: 2 }],
};

describe("egoNodes", () => {
  it("puts the center first, merges roles of duplicates, interleaves the kinds", () => {
    const nodes = egoNodes(input);
    expect(nodes).toEqual([
      { doc: 1, roles: ["center"] },
      { doc: 7, roles: ["similar"] },
      { doc: 6, roles: ["citation"] }, // highest citerank citer first
      { doc: 2, roles: ["reference", "similar"] },
      { doc: 3, roles: ["citation", "reference"] },
      { doc: 5, roles: ["citation"] },
      { doc: 4, roles: ["reference"] },
    ]);
  });

  it("respects maxNodes and perKind, never dropping the center", () => {
    const big = {
      center: 0,
      out: Array.from({ length: 300 }, (_, i) => 1000 + i),
      in: { docs: Array.from({ length: 300 }, (_, i) => 2000 + i), scores: new Array(300).fill(1) },
      sim: Array.from({ length: 60 }, (_, i) => ({ doc: 3000 + i })),
    };
    const nodes = egoNodes(big);
    expect(nodes).toHaveLength(EGO_CAPS.maxNodes);
    expect(nodes[0]).toEqual({ doc: 0, roles: ["center"] });
    const per = (r: string) => nodes.filter((n) => n.roles.includes(r as never)).length;
    expect(per("similar")).toBe(EGO_CAPS.perKind); // 50 + 50 + 50 + center = 151 > cap
    expect(per("reference")).toBeLessThanOrEqual(EGO_CAPS.perKind);
    expect(egoNodes(big, { ...EGO_CAPS, maxNodes: 1 })).toEqual([{ doc: 0, roles: ["center"] }]);
  });
});

describe("egoEdges", () => {
  it("links the center both ways, adds read neighbour edges once, and similar edges", () => {
    const nodes = egoNodes(input);
    const outOf = new Map([
      [5, [2, 4, 99]], // 99 is not in the graph
      [6, [5, 6]], // self-citation dropped
      [3, [4]],
    ]);
    const edges = egoEdges(input, nodes, outOf);
    const cites = edges.filter((e) => e.kind === "cites").map((e) => `${e.from}>${e.to}`);
    expect(cites.sort()).toEqual([
      "1>2",
      "1>3",
      "1>4",
      "3>1",
      "3>4",
      "5>1",
      "5>2",
      "5>4",
      "6>1",
      "6>5",
    ]);
    expect(edges.filter((e) => e.kind === "similar")).toEqual([
      { from: 1, to: 7, kind: "similar" },
      { from: 1, to: 2, kind: "similar" },
    ]);
  });
});

describe("linkBlocksFor", () => {
  it("chooses the blocks holding the most nodes", () => {
    const b = (k: number, i: number) => k * BLOCK_DOCS + i;
    const docs = [b(3, 0), b(3, 1), b(3, 2), b(0, 5), b(7, 1), b(7, 2)];
    expect(linkBlocksFor(docs, 2)).toEqual([3, 7]);
    expect(linkBlocksFor(docs, 10)).toEqual([3, 7, 0]);
    expect(linkBlocksFor([], 2)).toEqual([]);
  });
});
