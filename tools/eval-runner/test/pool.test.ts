import { describe, expect, it } from "vitest";
import { metaOf, poolOf } from "../src/pool.js";

describe("poolOf", () => {
  it("unions the systems' tops, keeping each system's rank", () => {
    const systems = new Map([
      ["lexical", [5, 1, 9, 7]],
      ["dense", [1, 2]],
      ["rrf", [1, 5, 2]],
    ]);
    expect(poolOf(3, systems, 3)).toEqual([
      { qid: 3, doc: 5, ranks: { lexical: 1, rrf: 2 } },
      { qid: 3, doc: 1, ranks: { lexical: 2, dense: 1, rrf: 1 } },
      { qid: 3, doc: 9, ranks: { lexical: 3 } },
      { qid: 3, doc: 2, ranks: { dense: 2, rrf: 3 } },
    ]);
    expect(poolOf(3, new Map([["x", []]]), 30)).toEqual([]);
  });
});

describe("metaOf", () => {
  it("ranks the source paper among the fused candidates", () => {
    expect(metaOf({ qid: 7, cls: "keyword", query: "q", source: "doc:42" }, [5, 42, 9])).toEqual({
      qid: 7,
      source_doc: 42,
      source_rank: 2,
      candidates: 3,
    });
  });

  it("gives null when the source paper is missing or untracked", () => {
    expect(metaOf({ qid: 1, cls: "natural", query: "q", source: "doc:3" }, [1, 2])).toMatchObject({
      source_doc: 3,
      source_rank: null,
    });
    expect(metaOf({ qid: 2, cls: "natural", query: "q", source: "citctx:ab" }, [1])).toMatchObject({
      source_doc: null,
      source_rank: null,
    });
  });
});
