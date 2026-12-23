import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  type Card,
  type DocRecord,
  writeCardBlock,
  writeCluster,
  writeDocBlock,
} from "../src/index.js";

/** Doc 04 §2 file-size assumptions, checked against real text (200 arXiv abstracts, CC0). */
const { papers } = JSON.parse(
  readFileSync(new URL("../../tokenizer/test/fixtures/arxiv-200.json", import.meta.url), "utf8"),
) as { papers: { title: string; abstract: string }[] };

function snippet(abstract: string): string {
  if (abstract.length <= 300) return abstract;
  const cut = abstract.lastIndexOf(" ", 300);
  return `${abstract.slice(0, cut > 200 ? cut : 300)}…`;
}

const block = Array.from(
  { length: 512 },
  (_, i) => papers[i % papers.length] as { title: string; abstract: string },
);

describe("size budgets (doc 04 §2)", () => {
  it("a cluster file of 244 docs is ~62 KB", () => {
    const n = 244;
    const file = writeCluster({
      projDim: 128,
      codes: new Uint8Array(n * 128),
      v: new Int8Array(n * 128),
      scale: new Array<number>(n).fill(0.01),
    });
    expect(file.length).toBe(32 + 4 + n * (128 + 128 + 2));
    expect(file.length).toBeLessThan(64 * 1024);
  });

  it("a card block of 512 real papers fits the ~150 KB estimate", () => {
    const cards: Card[] = block.map((p, i) => ({
      key: `oa:W${4_390_000_000 + i}`,
      title: p.title,
      nAuthors: 6,
      authors: ["Alexandra Konstantinidou", "Wei Zhang", "María José García-López"],
      venueShort: "NeurIPS",
      year: 2026,
      cites: 12,
      flags: 1,
      snippet: snippet(p.abstract),
    }));
    const bytes = writeCardBlock(cards).length;
    console.log(`card block: ${(bytes / 1024).toFixed(1)} KB`);
    expect(bytes).toBeLessThan(200 * 1024);
  });

  it("a doc block of 512 real papers fits the ~400 KB estimate", () => {
    const docs: DocRecord[] = block.map((p, i) => ({
      openalexId: 4_400_000_000 + i,
      title: p.title,
      abstract: p.abstract,
      authors: Array.from({ length: 6 }, (_, k) => ({ entityId: k, name: `Author Name ${k}` })),
      nAuthors: 6,
      venueName: "Advances in Neural Information Processing Systems",
      doi: `10.48550/arxiv.2612.${10000 + i}`,
      arxivId: `2612.${10000 + i}`,
      oaUrl: `https://arxiv.org/pdf/2612.${10000 + i}`,
      pubDate: "2026-12-20",
      nRefsExternal: 30,
    }));
    const bytes = writeDocBlock(docs).length;
    console.log(`doc block: ${(bytes / 1024).toFixed(1)} KB`);
    expect(bytes).toBeLessThan(600 * 1024);
  });
});
