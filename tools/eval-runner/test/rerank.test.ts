import { describe, expect, it } from "vitest";
import { PAGE_SIZE, rerankList } from "../src/rerank.js";

const order = Array.from({ length: 150 }, (_, i) => ({ id: 1000 + i, ltr: 5 - i / 10 }));
const q = { qid: 4, query: "graph transformers", class: "keyword" };

describe("rerankList", () => {
  it("signs the first page and keeps 100 papers for recall", () => {
    const r = rerankList(q, order, [1000, 1001], [1001, 1002]);
    expect(r.docs).toHaveLength(100);
    expect(r.ltr).toHaveLength(PAGE_SIZE);
    expect(r.ltr[3]).toBe(4.7); // wire-rounded, as in the token
    expect(r.overlap10).toBe(0.1);
    expect(r.qpp).toBe("rerank");
  });

  it("skips an easy query but always reranks a question", () => {
    const steep = order.map((e, i) => ({ id: e.id, ltr: i < 3 ? 10 : 0 }));
    const top = order.slice(0, 10).map((e) => e.id);
    expect(rerankList(q, steep, top, top).qpp).toBe("skip-easy");
    expect(rerankList({ ...q, class: "natural" }, steep, top, top).qpp).toBe("rerank");
  });

  it("writes null, not NaN, when a signal is missing", () => {
    const r = rerankList(q, order.slice(0, 1), null, [1]);
    expect([r.overlap10, r.gap, r.qpp]).toEqual([null, null, "skip-few"]);
  });
});
