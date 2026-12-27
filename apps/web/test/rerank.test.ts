import { describe, expect, it } from "vitest";
import { samePermutation } from "../src/components/ReorderableList.js";
import { applyRefined, clip, refine, rerankItems } from "../src/lib/rerank.js";
import type { Hit } from "../src/lib/search-query.js";

const hit = (doc: number, rank: number, over: Partial<Hit> = {}): Hit => ({
  doc,
  rank,
  isNew: false,
  key: `W${doc}`,
  url: null,
  loading: false,
  snippet: `snippet ${doc}`,
  paper: {
    title: `Title ${doc}`,
    authors: [],
    nAuthors: 0,
    venue: "",
    year: 2020,
    cites: 0,
    openAccess: false,
    retracted: false,
    preprint: false,
  },
  ...over,
});

const respond = (status: number, body: unknown) => async () =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

describe("refinement", () => {
  it("builds items from the rows on screen, clipped to the Worker's limits", () => {
    const long = hit(2, 2, { snippet: `${"word ".repeat(100)}end` });
    const items = rerankItems([2, 1], [hit(1, 1), long]);
    expect(items?.map((i) => i.doc)).toEqual([2, 1]);
    expect(items?.[0]?.snippet.length).toBeLessThanOrEqual(320);
    expect(items?.[0]?.snippet.endsWith(" ")).toBe(false);
    // A row whose card is missing: no refinement.
    expect(rerankItems([1], [hit(1, 1, { paper: null })])).toBeNull();
    expect(clip("short", 10)).toBe("short");
    expect(clip("abcd efgh", 7)).toBe("abcd");
    // No space in the back half: a hard cut beats losing most of the text.
    expect(clip("abc defgh", 6)).toBe("abc de");
  });

  it("reorders the reranked rows in their own slots; other rows stay; ranks follow", () => {
    const hits = [hit(1, 1), hit(9, 2, { isNew: true }), hit(2, 3), hit(3, 4)];
    const out = applyRefined(hits, { order: [3, 1, 2] });
    expect(out.map((h) => h.doc)).toEqual([3, 9, 1, 2]);
    expect(out.map((h) => h.rank)).toEqual([1, 2, 3, 4]);
    // Page 2 keeps its rank offset.
    const p2 = applyRefined([hit(5, 21), hit(6, 22)], { order: [6, 5] });
    expect(p2.map((h) => [h.doc, h.rank])).toEqual([
      [6, 21],
      [5, 22],
    ]);
  });

  it("accepts only a full, clean answer about the same docs", async () => {
    const items = [
      { doc: 1, title: "a", snippet: "" },
      { doc: 2, title: "b", snippet: "" },
    ];
    expect(
      await refine("t", items, undefined, respond(200, { order: [2, 1], degraded: [] })),
    ).toEqual({
      order: [2, 1],
    });
    for (const [status, body] of [
      [200, { order: [1, 2], degraded: ["rerank"] }],
      [200, { order: [2, 3], degraded: [] }],
      [200, { order: [2], degraded: [] }],
      [409, { title: "used" }],
      [200, { nope: true }],
    ] as const) {
      expect(await refine("t", items, undefined, respond(status, body))).toBeNull();
    }
  });

  it("tells a reorder from new rows", () => {
    expect(samePermutation("1,2,3", "3,1,2")).toBe(true);
    expect(samePermutation("1,2,3", "1,2,4")).toBe(false);
    expect(samePermutation("1,2", "1,2,3")).toBe(false);
  });
});
