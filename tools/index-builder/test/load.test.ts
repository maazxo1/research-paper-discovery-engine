/** The streaming loader on a hand-off with several row groups (pipeline/tests/make_export_mini.py). */
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { loadSample, openCorpus } from "../src/load.js";

const MINI = join(import.meta.dirname, "fixtures/export-mini");

describe("openCorpus", () => {
  it("streams every document across row groups, in order", async () => {
    const corpus = await openCorpus(MINI);
    const docs = [];
    for await (const d of corpus.docs()) docs.push(d);
    expect(docs.map((d) => d.docId)).toEqual(Array.from({ length: 20 }, (_, i) => i));
    expect(docs[17]).toMatchObject({
      title: "Paper 17 über Σ-graphs",
      openalexId: 4_000_000_017,
      authors: ["Author 0", "Author 1"],
      arxivId: "arxiv_id 17",
      citedBy: 17,
      venuePrior: 28,
    });
  });

  it("reads the citation columns whole", async () => {
    const { edges } = await openCorpus(MINI);
    expect(Array.from(edges.src)).toEqual(Array.from({ length: 40 }, (_, e) => e >> 1));
    expect(Array.from(edges.dst)).toEqual(
      Array.from({ length: 40 }, (_, e) => ((e >> 1) * 7 + 1 + (e % 2)) % 20),
    );
  });

  it("loadSample holds the same documents", async () => {
    const { docs, meta } = await loadSample(MINI);
    expect(docs).toHaveLength(meta.n_docs);
  });
});
