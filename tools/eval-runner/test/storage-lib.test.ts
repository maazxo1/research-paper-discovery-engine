import { computeImpacts, type LexDoc } from "@rpde/index-builder/lexical";
import { describe, expect, it } from "vitest";
import {
  pairedInterval,
  postingBytes,
  pruned,
  quantised,
  score,
  shuffled,
} from "../src/storage-lib.js";

const doc = (title: string, abstract = ""): LexDoc => ({ title, abstract, authors: [], venue: "" });
const table = computeImpacts([
  doc("graph search", "graph graph index"),
  doc("vector search", "vector index of papers"),
  doc("search", "graph"),
  doc("ranking papers", "search search search ranking"),
]);

describe("storage experiments", () => {
  it("8 bits give the impacts the index stores", () => {
    expect([...quantised(table, 8)]).toEqual([...table.quantized]);
    expect(Math.max(...quantised(table, 6))).toBeLessThanOrEqual(63);
    expect(Math.min(...quantised(table, 6))).toBeGreaterThanOrEqual(1);
  });

  it("pruning keeps the best postings of common terms, in doc order, and nothing else changes", () => {
    expect(pruned(table, Number.POSITIVE_INFINITY, 0)).toEqual(table);
    const p = pruned(table, 2, 2);
    const t = table.termId.get("search") as number;
    const all = table.docs.slice(table.offsets[t], table.offsets[t + 1]);
    const kept = p.docs.slice(p.offsets[t], p.offsets[t + 1]);
    expect(all).toHaveLength(4);
    expect(kept).toHaveLength(2);
    expect([...kept]).toEqual([...kept].sort());
    const impactOf = (d: number) =>
      table.quantized[(table.offsets[t] as number) + all.indexOf(d)] as number;
    const dropped = [...all].filter((d) => !kept.includes(d));
    expect(Math.min(...[...kept].map(impactOf))).toBeGreaterThanOrEqual(
      Math.max(...dropped.map(impactOf)),
    );
    const rare = table.termId.get("vector") as number;
    expect(p.docs.slice(p.offsets[rare], p.offsets[rare + 1])).toEqual(
      table.docs.slice(table.offsets[rare], table.offsets[rare + 1]),
    );
  });

  it("neighbouring doc ids take fewer bytes than scattered ones, for the same segments", () => {
    const n = 4096;
    const list = {
      offsets: Uint32Array.of(0, n / 8),
      docs: Uint32Array.from({ length: n / 8 }, (_, i) => i),
    };
    const level = new Uint8Array(n / 8).fill(7);
    const near = postingBytes(list, level);
    const far = postingBytes(list, level, shuffled(n, 1));
    expect(near.segments).toBe(1);
    expect(far.segments).toBe(1);
    expect(near.bytes).toBeLessThan(far.bytes / 2);
  });

  it("scores like `rpde eval litsearch`", () => {
    expect(score([5, 9, 7], new Set([5]))).toEqual({ r20: 1, ndcg10: 1 });
    expect(score([9, 5], new Set([5, 6])).ndcg10).toBeCloseTo(
      1 / Math.log2(3) / (1 + 1 / Math.log2(3)),
    );
  });

  it("the interval of a difference covers its mean, and is a point without noise", () => {
    expect(pairedInterval([2, 2, 2], [1, 1, 1])).toEqual([1, 1]);
    const a = Array.from({ length: 200 }, (_, i) => (i % 2 === 0 ? 1 : 0));
    const [lo, hi] = pairedInterval(a, new Array(200).fill(0));
    expect(lo).toBeGreaterThan(0.4);
    expect(hi).toBeLessThan(0.6);
  });
});
