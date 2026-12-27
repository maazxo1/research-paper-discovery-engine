import { describe, expect, it } from "vitest";
import { rerankDecide } from "../src/rerank-rule.js";

describe("rerank rule", () => {
  it("reranks while any budget is left", () => {
    expect(rerankDecide(20, 1)).toBe("rerank");
    expect(rerankDecide(2, 0.001)).toBe("rerank");
  });

  it("never reranks without a known budget or with fewer than two results", () => {
    expect(rerankDecide(20, 0)).toBe("skip-budget");
    expect(rerankDecide(20, Number.NaN)).toBe("skip-budget");
    expect(rerankDecide(1, 1)).toBe("skip-few");
  });
});
