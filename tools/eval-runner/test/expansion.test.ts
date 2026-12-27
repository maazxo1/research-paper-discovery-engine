import { describe, expect, it } from "vitest";
import { ExpansionStats, withExpansion } from "../src/expansion.js";

describe("row F order", () => {
  it("keeps the seeds, then the expanded papers, then the rest, without duplicates", () => {
    expect(withExpansion([1, 2, 3, 4, 5], [9, 4], 2)).toEqual([1, 2, 9, 4, 3, 5]);
    expect(withExpansion([1, 2], [], 2)).toEqual([1, 2]);
  });
});

describe("expansion stats", () => {
  it("counts gold papers outside the seeds, reached, and new to the candidates", () => {
    const s = new ExpansionStats(2);
    s.add([1, 2, 3, 4], [4, 9], [1, 3, 4, 9]); // 1 is a seed; 4 was ranked low; 9 is new
    s.add([1, 2], [], [7]);
    expect(s.summary()).toMatchObject({
      seeds: 2,
      gold_missed: 4,
      gold_reached: 2,
      gold_reached_new: 1,
      added: { max: 2 },
    });
  });
});
