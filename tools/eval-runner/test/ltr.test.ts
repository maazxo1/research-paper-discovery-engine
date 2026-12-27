import { plan } from "@rpde/query-parser";
import { describe, expect, it } from "vitest";
import { encodeNpy, parseNpyF32 } from "../src/disk.js";
import { parseLtrQuery } from "../src/ltr.js";

describe("encodeNpy", () => {
  it("round-trips float32 through the reader and aligns the header to 64 bytes", () => {
    const data = Float32Array.from([1, 2.5, -3, Number.NaN, 0, 6]);
    const b = encodeNpy(data, 2, 3);
    const hlen = new DataView(b.buffer).getUint16(8, true);
    expect((10 + hlen) % 64).toBe(0);
    const m = parseNpyF32(b);
    expect([m.rows, m.cols]).toEqual([2, 3]);
    expect([...m.row(1)]).toEqual([Number.NaN, 0, 6]);
  });

  it("writes float64 and int32 with NumPy's descr", () => {
    const f8 = encodeNpy(Float64Array.from([0.1 + 0.2]), 1, 1);
    const header = new TextDecoder().decode(f8.subarray(10, 74));
    expect(header).toContain("'descr': '<f8'");
    expect(new DataView(f8.buffer).getFloat64(f8.length - 8, true)).toBe(0.1 + 0.2);
    expect(new TextDecoder().decode(encodeNpy(Int32Array.from([1, 2]), 1, 2))).toContain("<i4");
    expect(() => encodeNpy(Float64Array.from([1, 2]), 3, 1)).toThrow(/shape/);
  });
});

describe("parseLtrQuery", () => {
  it("adds the production parser's class and dense text, keeping the grades", () => {
    const q = parseLtrQuery({
      qid: 7,
      split: "dev",
      query: "contrastive learning of sentence embeddings",
      grades: { "12": 3, "40": 1 },
    });
    expect(q.grades).toEqual({ "12": 3, "40": 1 });
    const p = plan("contrastive learning of sentence embeddings");
    expect([q.class, q.dense_text]).toEqual([p.class, p.denseText]);
    expect(q.dense_text.length).toBeGreaterThan(0);
  });

  it("refuses a qid the int32 dump cannot hold", () => {
    const base = { split: "dev", query: "graph neural networks", grades: { "1": 3 } };
    for (const qid of ["00ab" as unknown as number, -1, 1.5, 2 ** 31]) {
      expect(() => parseLtrQuery({ ...base, qid })).toThrow(/int32/);
    }
  });
});
