import { describe, expect, it } from "vitest";
import { overlapAt10, qppDecide, scoreGap } from "../src/qpp-v1.js";

const base = { queryClass: "keyword", overlap10: 0.2, gap: 0.5, budgetLeft: 0.9, candidates: 25 };

describe("qpp rule v1", () => {
  it("skips easy queries: engines agree and the top result stands out", () => {
    expect(qppDecide({ ...base, overlap10: 0.7, gap: 3 })).toBe("skip-easy");
    expect(qppDecide({ ...base, overlap10: 0.7, gap: 1 })).toBe("rerank");
    expect(qppDecide({ ...base, overlap10: 0.3, gap: 3 })).toBe("rerank");
  });

  it("always reranks natural-language questions above 30% budget", () => {
    const easyNl = { ...base, queryClass: "natural", overlap10: 0.9, gap: 5 };
    expect(qppDecide(easyNl)).toBe("rerank");
    expect(qppDecide({ ...easyNl, budgetLeft: 0.2 })).toBe("skip-easy");
  });

  it("never reranks without budget or with fewer than two results", () => {
    expect(qppDecide({ ...base, budgetLeft: 0 })).toBe("skip-budget");
    expect(qppDecide({ ...base, candidates: 1 })).toBe("skip-few");
  });

  it("an unknown signal (NaN) does not make a query look easy", () => {
    expect(qppDecide({ ...base, overlap10: Number.NaN, gap: 9 })).toBe("rerank");
    expect(qppDecide({ ...base, overlap10: 1, gap: Number.NaN })).toBe("rerank");
  });
});

describe("signals", () => {
  it("overlap@10 counts shared ids in the two top tens", () => {
    const lex = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    expect(overlapAt10(lex, [10, 9, 99, 98, 97, 96, 95, 94, 93, 11])).toBe(0.2);
    expect(overlapAt10(lex, null)).toBeNaN();
  });

  it("the gap is in standard deviations of the top 25", () => {
    expect(scoreGap([5, 4, 3])).toBeNaN();
    expect(scoreGap(new Array(25).fill(1))).toBe(0);
    const s = Array.from({ length: 25 }, (_, i) => 25 - i);
    const sd = Math.sqrt(s.reduce((a, b) => a + (b - 13) ** 2, 0) / 25);
    expect(scoreGap(s)).toBeCloseTo(9 / sd);
  });
});
