import { DatabaseSync } from "node:sqlite";
import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  containsGroup,
  FIELDS,
  MAX_EXCLUDE_TERMS,
  MAX_LEX_TERMS,
  parse,
  plan,
  print,
  termCapWarning,
} from "../src/index.js";

// Strings with the characters that matter to the grammar, plus arbitrary Unicode.
const grammarChar = fc.constantFrom(
  " ",
  "\t",
  "-",
  '"',
  ":",
  ".",
  ">",
  "<",
  "*",
  "(",
  ")",
  "^",
  "'",
);
const fieldWord = fc.constantFrom(...FIELDS, "AUTHOR", "foo");
const queryish = fc.oneof(
  fc.string({ maxLength: 120 }),
  fc.string({ unit: "grapheme", maxLength: 80 }),
  fc
    .array(
      fc.oneof(
        grammarChar,
        fieldWord,
        fc.string({ maxLength: 6 }),
        fc.constantFrom("2020", "2018..2022", "10.1145/x"),
      ),
      {
        maxLength: 25,
      },
    )
    .map((a) => a.join("")),
);

/** A real FTS5 table with D1's tokenizer settings (migrations/0001_init.sql). */
const db = new DatabaseSync(":memory:");
db.exec(
  "CREATE VIRTUAL TABLE delta_fts USING fts5(title, abstract, authors, tokenize = 'porter unicode61 remove_diacritics 2')",
);
db.prepare("INSERT INTO delta_fts (title, abstract, authors) VALUES (?, ?, ?)").run(
  "Attention Is All You Need",
  "The dominant sequence transduction models are based on recurrent networks.",
  "Ashish Vaswani Noam Shazeer",
);
const match = db.prepare("SELECT rowid FROM delta_fts WHERE delta_fts MATCH ? ORDER BY rank");

describe("parser properties", () => {
  it("never throws, and parse(print(ast)) == ast", () => {
    fc.assert(
      fc.property(queryish, (q) => {
        const ast = parse(q);
        expect(parse(print(ast))).toEqual(ast);
      }),
      { numRuns: 2000 },
    );
  });

  it("plan never throws and respects its caps", () => {
    fc.assert(
      fc.property(queryish, (q) => {
        const p = plan(q);
        expect(p.lexTerms.length).toBeLessThanOrEqual(MAX_LEX_TERMS);
        expect(new Set(p.lexTerms.map((t) => t.term)).size).toBe(p.lexTerms.length);
      }),
      { numRuns: 1000 },
    );
  });

  it("the FTS5 expression is always accepted by SQLite FTS5", () => {
    fc.assert(
      fc.property(queryish, (q) => {
        const { fts } = plan(q);
        if (fts !== null) expect(() => match.all(fts)).not.toThrow();
      }),
      { numRuns: 1000 },
    );
  });

  it("FTS5 operators in user input stay literal (no injection)", () => {
    for (const q of [
      'title:"x" OR 1',
      "NEAR(a b)",
      "a AND NOT b",
      "col:* ^x",
      '"unclosed',
      'a"b"c',
    ]) {
      const { fts } = plan(q);
      if (fts !== null) expect(() => match.all(fts)).not.toThrow();
    }
  });
});

describe("parse", () => {
  it("reads fields, phrases, negation and quoted values", () => {
    expect(parse('-"neural networks" author:"de la Cruz" YEAR:2020 foo:bar -x').clauses).toEqual([
      { kind: "phrase", neg: true, text: "neural networks" },
      { kind: "field", neg: false, field: "author", value: "de la Cruz", quoted: true },
      { kind: "field", neg: false, field: "year", value: "2020", quoted: false },
      { kind: "term", neg: false, text: "foo:bar" },
      { kind: "term", neg: true, text: "x" },
    ]);
  });

  it("treats a lone dash, empty field values and unclosed quotes sensibly", () => {
    expect(parse('- author: "open').clauses).toEqual([
      { kind: "term", neg: false, text: "-" },
      { kind: "term", neg: false, text: "author:" },
      { kind: "phrase", neg: false, text: "open" },
    ]);
  });
});

describe("plan", () => {
  it("keyword query: analysed terms, bigrams, dense text, OR-ed FTS", () => {
    const p = plan("graph neural networks");
    expect(p.class).toBe("keyword");
    expect(p.lexTerms.map((t) => t.term)).toEqual(
      expect.arrayContaining(["graph", "neural", "network", "graph neural", "neural network"]),
    );
    expect(p.denseText).toBe("graph neural networks");
    expect(p.fts).toBe('("graph" OR "neural" OR "networks")');
    expect(p.ftsAll).toBe('("graph" AND "neural" AND "networks")');
    // Filler words are neither required nor allowed to match on their own.
    expect(plan("what is the role of attention").fts).toBe('("role" OR "attention")');
    expect(plan('"state of the art"').fts).toBe('("state of the art")');
    expect(p.weights).toEqual({ lexical: 1, dense: 0.6 });
  });

  it("offers plain words of short keyword queries as surname guesses", () => {
    expect(plan("Vaswani attention").nameGuesses).toEqual([
      { term: "a:vaswani", word: plan("Vaswani").lexTerms[0]?.term },
      { term: "a:attention", word: "attent" },
    ]);
    // Guesses never count as search terms: the ranker's query features stay as trained.
    expect(plan("Vaswani attention").lexTerms.some((t) => t.term.startsWith("a:"))).toBe(false);
    for (const q of [
      "attention", // one word
      "how does attention work", // a question
      "deep learning for very long document image segmentation", // too long
      "author:vaswani attention", // the author is given
      '"smith waterman"', // a phrase
      "",
    ]) {
      expect(plan(q).nameGuesses, q).toEqual([]);
    }
    const terms = plan("smith -jones of 2020 gpt4").nameGuesses.map((g) => g.term);
    expect(terms).toEqual(["a:smith"]);
  });

  it("fills the term slots with every word before any bigram", () => {
    // 13 distinct content words: 12 slots, all words, the shortest word dropped, no bigrams.
    const q =
      "are there methods compressing pretrained transformers using distillation pruning quantization sparsity adapters lowrank factorization efficiently";
    const p = plan(q);
    const terms = p.lexTerms.map((t) => t.term);
    expect(terms).toHaveLength(MAX_LEX_TERMS);
    expect(terms.some((t) => t.includes(" "))).toBe(false);
    expect(p.warnings).toContain(termCapWarning(MAX_LEX_TERMS));
    // Seven words and their pairs are over the cap, but no word is lost: nothing to report.
    const fits = plan("contrastive pretraining objectives improve multilingual sentence retrieval");
    expect(fits.lexTerms).toHaveLength(MAX_LEX_TERMS);
    expect(fits.warnings).toEqual([]);
    // A short query keeps all its words and adds bigrams after them.
    const short = plan("graph neural networks").lexTerms.map((t) => t.term);
    expect(short.slice(0, 3).every((t) => !t.includes(" "))).toBe(true);
    expect(short.slice(3).every((t) => t.includes(" "))).toBe(true);
    // Explicit clauses still come first.
    expect(plan("author:lecun title:convolution deep learning networks").lexTerms[0]?.term).toBe(
      "a:lecun",
    );
  });

  it("natural-language questions weight dense retrieval higher", () => {
    for (const q of [
      "how do transformers handle long context",
      "methods for detecting label noise in crowdsourced annotations",
    ]) {
      expect(plan(q).class).toBe("natural");
      expect(plan(q).weights).toEqual({ lexical: 0.5, dense: 1 });
    }
  });

  it("fields become fielded terms, filters and graph constraints", () => {
    const p = plan(
      'author:Vaswani venue:NeurIPS title:attention year:2017..2019 type:preprint cites:arxiv:1706.03762 -"recurrent networks"',
    );
    expect(p.lexTerms).toEqual(
      expect.arrayContaining([
        { term: "a:vaswani", titleOnly: false },
        { term: "v:neurips", titleOnly: false },
        { term: "attent", titleOnly: true },
      ]),
    );
    expect(p.filters).toEqual({ yearMin: 2017, yearMax: 2019, type: "preprint" });
    expect(p.cites).toEqual(["arxiv:1706.03762"]);
    expect(p.excludeGroups[0]).toEqual(["recurr network"]);
    expect(p.denseText).toBe("attention");
    expect(p.fts).toBe('(authors : "vaswani" OR title : "attention") NOT ("recurrent networks")');
  });

  it("year forms", () => {
    expect(plan("year:>2019").filters).toEqual({ yearMin: 2020 });
    expect(plan("year:<2000").filters).toEqual({ yearMax: 1999 });
    expect(plan("year:2021 year:2018..2022").filters).toEqual({ yearMin: 2021, yearMax: 2021 });
    expect(plan("year:20x").warnings[0]).toMatch(/not a year/);
    expect(plan("year:2019 year:2015").warnings).toContain("the year filters exclude every year");
  });

  it("ids and pasted ids are navigational", () => {
    expect(plan("doi:10.18653/v1/N19-1423")).toMatchObject({
      class: "navigational",
      ids: ["doi:10.18653/v1/N19-1423"],
    });
    expect(plan("https://doi.org/10.1145/3292500.3330701").ids).toEqual([
      "https://doi.org/10.1145/3292500.3330701",
    ]);
    expect(plan("W2741809807").class).toBe("navigational");
    expect(plan("arxiv:not-an-id!").warnings[0]).toMatch(/not a valid paper id/);
    expect(plan("bert").class).toBe("keyword");
  });

  it("author/venue-only queries are author-centric", () => {
    expect(plan("author:Hinton venue:Nature")).toMatchObject({ class: "author", denseText: "" });
  });

  it("negation excludes words, and phrases as phrases", () => {
    expect(plan("transformers -vision").excludeGroups).toEqual([["vision"]]);
    expect(plan('transformers -"computer vision"').excludeGroups).toEqual([
      ["comput vision"],
      ["comput visionbas"],
      ["computervis"],
    ]);
    expect(plan("-only").fts).toBeNull();
  });

  it("a negated phrase needs all its parts, and stopwords inside it do not void it", () => {
    const first = (q: string) => plan(q).excludeGroups[0];
    expect(first('x -"graph neural network"')).toEqual(["graph neural", "neural network"]);
    expect(first('x -"internet of things"')).toEqual(["internet", "thing"]);
    expect(plan("x -self-supervised")).toMatchObject({
      excludeGroups: [["selfsupervis"], ["self supervis"]],
      fts: '("x") NOT ("self supervised")',
    });
    expect(first('x -venue:"neural information"')).toEqual(["v:neural", "v:information"]);
    const common = plan('x -"the model"');
    expect(common.excludeGroups).toEqual([]);
    expect(common.warnings[0]).toMatch(/only common words/);
  });

  it("caps excluded terms, keeping every phrase before any other spelling", () => {
    const phrases = ["deep learning", "neural networks", "language models", "computer vision"];
    const p = plan(`x ${phrases.map((t) => `-"${t}"`).join(" ")}`);
    expect(p.excludeGroups.slice(0, 4).map((g) => g[0])).toEqual([
      "deep learn",
      "neural network",
      "languag model",
      "comput vision",
    ]);
    expect(new Set(p.excludeGroups.flat()).size).toBeLessThanOrEqual(MAX_EXCLUDE_TERMS);
    expect(p.warnings).toEqual([]);
    const nine = plan(
      `x ${"abcdefghi"
        .split("")
        .map((c) => `-${c}lpha`)
        .join(" ")}`,
    );
    expect(nine.warnings[0]).toContain(`first ${MAX_EXCLUDE_TERMS}`);
  });

  it("finds an excluded phrase in a text in each of its spellings", () => {
    const { excludeGroups } = plan('x -"deep learning"');
    for (const t of ["Deep Learning for X", "a deep learning-based method", "Deep-learning tools"])
      expect(containsGroup(t, excludeGroups), t).toBe(true);
    expect(containsGroup("Learning deep features", excludeGroups)).toBe(false);
    expect(containsGroup("anything", [])).toBe(false);
  });

  it("caps lexical terms, keeping fielded and phrase terms first", () => {
    const p = plan(
      `author:Lecun ${"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu"}`,
    );
    expect(p.lexTerms).toHaveLength(MAX_LEX_TERMS);
    expect(p.lexTerms[0]?.term).toBe("a:lecun");
    expect(p.warnings.some((w) => w.includes("terms are used"))).toBe(true);
  });
});
