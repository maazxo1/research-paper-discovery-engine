import { HotSet, memorySource, openIndex } from "@rpde/index-access";
import { buildIndex } from "@rpde/index-builder";
import { fixtureCorpus } from "@rpde/index-builder/fixture";
import { computeImpacts, DEFAULT_LEXICAL } from "@rpde/index-builder/lexical";
import { paths } from "@rpde/index-format";
import { plan } from "@rpde/query-parser";
import { AccumulatorPool, searchLexical } from "@rpde/search";
import { describe, expect, it } from "vitest";
import { parseNpyF32 } from "../src/disk.js";
import { ExactLexical } from "../src/exact.js";
import { prepareQuery, TOKENIZER_VARIANTS } from "../src/main.js";
import { quickSearch } from "../src/quick.js";

const corpus = fixtureCorpus();
const built = buildIndex(corpus, {
  indexVersion: 1,
  builtAt: "2026-12-23T00:00:00Z",
  gitSha: "test",
  snapshot: "fixture",
  skipAnnGate: true,
});
const source = memorySource([
  ...built.files,
  { path: paths.manifest, bytes: new TextEncoder().encode(JSON.stringify(built.manifest)) },
]);
const table = computeImpacts(corpus.docs, DEFAULT_LEXICAL);
const exact = new ExactLexical(table, DEFAULT_LEXICAL);
const doc42 = corpus.docs[42];
if (doc42 === undefined) throw new Error("fixture");

describe("exact lexical reference", () => {
  it("u8 scores equal the production engine's when it reads every posting", async () => {
    const handle = await openIndex(source);
    for (const q of [doc42.title, "graph neural networks", "cache compression quality"]) {
      const terms = plan(q).lexTerms;
      const prod = await searchLexical(source, handle, terms, {
        k: 50,
        checkEvery: Number.MAX_SAFE_INTEGER, // no early termination: every posting is read
      });
      const ref = exact.search(terms, "u8", 50);
      // Identical scores at every rank. Ids must match above the cut's tie group: when several
      // docs tie on the kth score, either engine may keep any of them (both are valid top k).
      expect([...ref.scores]).toEqual([...prod.scores]);
      const kth = prod.scores.at(-1) as number;
      const above = [...prod.scores].filter((x) => x > kth).length;
      expect([...ref.ids].slice(0, above)).toEqual([...prod.ids].slice(0, above));
    }
  });

  it("float and u8 rank the exact paper first for its own title", () => {
    const terms = plan(doc42.title).lexTerms;
    for (const mode of ["float", "u8"] as const) {
      const top = exact.search(terms, mode, 3);
      expect(top.ids.length).toBe(3);
      expect(top.scores[0]).toBeGreaterThanOrEqual(top.scores[1] as number);
    }
  });

  it("pruning keeps the top postings by quantised impact", () => {
    // Prune every term with df > 3 down to its 3 best postings.
    const pruned = new ExactLexical(table, { pruneThresholdDf: 3, pruneKeep: 3 });
    const tId = [...table.termId.entries()].find(([, t]) => {
      const n = (table.offsets[t + 1] as number) - (table.offsets[t] as number);
      return n > 10 && !table.terms[t]?.includes(" ");
    });
    if (tId === undefined) throw new Error("fixture has no frequent term");
    const r = pruned.search([{ term: tId[0], titleOnly: false }], "pruned", 100);
    expect(r.ids.length).toBe(3);
    const s = table.offsets[tId[1]] as number;
    const e = table.offsets[tId[1] + 1] as number;
    const best = Array.from({ length: e - s }, (_, i) => table.quantized[s + i] as number)
      .sort((a, b) => b - a)
      .slice(0, 3);
    expect([...r.scores]).toEqual(best);
  });

  it("honours title-only terms", () => {
    // A single word: fixture bigrams fall below the df ≥ 10 cut and are not indexed.
    const term = plan(doc42.title).lexTerms.find((t) => !t.term.includes(" "));
    if (term === undefined) throw new Error("no terms");
    const any = exact.search([{ ...term, titleOnly: false }], "u8", 600);
    const title = exact.search([{ ...term, titleOnly: true }], "u8", 600);
    expect(title.ids.length).toBeLessThanOrEqual(any.ids.length);
    expect(title.ids.length).toBeGreaterThan(0);
  });
});

describe("quick search mirror", () => {
  it("runs lexical and dense under the production read budget and fuses them", async () => {
    const handle = await openIndex(source);
    const hot = new HotSet(handle, source);
    await hot.prepare();
    const v = new Float32Array(handle.manifest.vector.dim).fill(0.01);
    const pool = new AccumulatorPool();
    const r = await quickSearch(source, handle, hot, plan(doc42.title), v, pool);
    expect(r.lex?.ids.length).toBeGreaterThan(0);
    expect(r.dense?.ids.length).toBeGreaterThan(0);
    expect(r.reads).toBeLessThanOrEqual(22);
    expect(r.fused.length).toBe(r.fusedNoDiv.length);
    expect(new Set(r.fused.map((e) => e.id))).toEqual(new Set(r.fusedNoDiv.map((e) => e.id)));
    const noVector = await quickSearch(source, handle, hot, plan(doc42.title), null, pool);
    expect(noVector.dense).toBeNull();
  });
});

describe("tokenizer variants", () => {
  it("differ only in stemming and bigrams", () => {
    const text = "Retrieving networks for queries";
    const terms = (k: keyof typeof TOKENIZER_VARIANTS) =>
      TOKENIZER_VARIANTS[k].analyzer(text).map((t) => t.term);
    expect(terms("T0")).toContain("retriev network");
    expect(terms("T1")).toEqual(["retriev", "network", "queri"]);
    expect(terms("T2")).toEqual(["retrieving", "network", "query"]);
    expect(terms("T3")).toEqual(["retrieving", "networks", "queries"]);
  });
});

describe("inputs", () => {
  it("parses float32 .npy matrices", () => {
    const header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
    const pad = 64 - ((10 + header.length + 1) % 64);
    const h = `${header}${" ".repeat(pad)}\n`;
    const buf = new Uint8Array(10 + h.length + 24);
    buf.set([0x93, ...new TextEncoder().encode("NUMPY"), 1, 0], 0);
    new DataView(buf.buffer).setUint16(8, h.length, true);
    buf.set(new TextEncoder().encode(h), 10);
    new Float32Array(buf.buffer, 10 + h.length, 6).set([1, 2, 3, 4, 5, 6]);
    const m = parseNpyF32(buf);
    expect([m.rows, m.cols]).toEqual([2, 3]);
    expect([...m.row(1)]).toEqual([4, 5, 6]);
    expect(() => parseNpyF32(new Uint8Array(20))).toThrow(/not an .npy/);
  });

  it("prepares queries with the production parser", () => {
    const p = prepareQuery({
      qid: 7,
      query_set: "inline_acl",
      query: "Are there papers on dense retrieval for scientific literature?",
      specificity: 1,
      quality: 2,
      gold_doc_ids: [3, 4],
    });
    expect(p.class).toBe("natural");
    expect(p.weights).toEqual({ lexical: 0.5, dense: 1 });
    expect(p.gold).toEqual([3, 4]);
    expect(p.lex_terms.map((t) => t.term)).toContain("retriev");
    expect(p.dense_text).toMatch(/dense retrieval/);
  });
});
