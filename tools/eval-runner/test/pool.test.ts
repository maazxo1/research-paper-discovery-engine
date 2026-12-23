import { describe, expect, it } from "vitest";
import { poolOf } from "../src/pool.js";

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
