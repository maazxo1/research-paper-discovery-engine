import { readFileSync } from "node:fs";
import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  analyze,
  analyzeQuery,
  authorTerm,
  fold,
  STOPWORDS,
  TOKENIZER_VERSION,
  type TokenKind,
  terms,
  venueTerms,
} from "../src/index.js";

const of = (text: string, kind?: TokenKind): string[] =>
  analyze(text)
    .filter((t) => kind === undefined || t.kind === kind)
    .map((t) => t.term);

describe("scientific text", () => {
  it("indexes hyphenated names joined and as parts", () => {
    expect(of("GPT-4")).toEqual(["gpt", "4", "gpt4"]);
    expect(of("U-Net")).toEqual(["u", "net", "unet"]);
    expect(of("ResNet-50", "compound")).toEqual(["resnet50"]);
    expect(of("e-mail", "compound")).toEqual(["email"]);
    // the joined form is what a query without the hyphen produces
    expect(analyzeQuery("unet")).toEqual(["unet"]);
    expect(analyzeQuery("gpt4")).toEqual(["gpt4"]);
  });

  it("keeps decimals whole and splits other dots", () => {
    expect(of("1.5B")).toEqual(["1.5b"]);
    expect(of("v2.0", "word")).toEqual(["v2.0"]);
    expect(of("e.g.", "part")).toEqual(["e", "g"]);
  });

  it("removes possessives", () => {
    expect(of("BERT's")).toEqual(["bert"]);
    expect(of("Dijkstra’s algorithm", "word")).toEqual(["dijkstra", "algorithm"]);
  });

  it("folds accents, ligatures and compatibility forms", () => {
    expect(of("naïve")).toEqual(["naiv"]);
    expect(of("ﬁne-tuning", "compound")).toEqual(["finetun"]);
    expect(of("Ｘ²")).toEqual(["x2"]);
    expect(of("α-helix", "part")).toEqual(["α", "helix"]);
    expect(of("re\u00adtrieval")).toEqual(["retriev"]);
  });

  it("keeps the unstemmed form of acronyms and singularises plural acronyms", () => {
    expect(of("ROUGE")).toEqual(["roug", "rouge"]);
    expect(of("LLMs")).toEqual(["llm"]);
    expect(of("CNNs and GPUs")).toEqual(["cnn", "gpu"]);
    expect(of("IT systems", "word")).toEqual(["it", "system"]); // caps stopword kept
    expect(of("it systems", "word")).toEqual(["system"]);
  });

  it("does not treat shouted titles as acronyms", () => {
    expect(of("A SURVEY OF GRAPH NEURAL NETWORKS", "word")).toEqual([
      "survey",
      "graph",
      "neural",
      "network",
    ]);
  });

  it("removes exactly the Lucene English stopwords", () => {
    expect(STOPWORDS.size).toBe(33);
    expect(of("the retrieval of information is not a system", "word")).toEqual([
      "retriev",
      "inform",
      "system",
    ]);
  });

  it("forms bigrams only between adjacent primary terms", () => {
    expect(of("dense passage retrieval", "bigram")).toEqual(["dens passag", "passag retriev"]);
    expect(of("retrieval of documents", "bigram")).toEqual([]); // stopword breaks
    expect(of("graph. Neural", "bigram")).toEqual([]); // punctuation breaks
    expect(of("graph U-Net model", "bigram")).toEqual(["graph unet", "unet model"]);
  });

  it("returns offsets that cover the source word", () => {
    const text = "Les modèles naïfs, GPT-4's U-Net";
    const src = text.normalize("NFC");
    for (const t of analyze(text)) {
      expect(t.start).toBeGreaterThanOrEqual(0);
      expect(t.end).toBeLessThanOrEqual(src.length);
      expect(t.end).toBeGreaterThan(t.start);
    }
    const gpt = analyze(text).find((t) => t.term === "gpt4");
    expect(gpt && src.slice(gpt.start, gpt.end)).toBe("GPT-4");
  });

  it("drops over-long tokens", () => {
    expect(of("x".repeat(65))).toEqual([]);
    expect(of("x".repeat(64))).toHaveLength(1);
  });
});

describe("fielded terms", () => {
  it("extracts author surnames", () => {
    expect(authorTerm("José García-López")).toBe("a:garcialopez");
    expect(authorTerm("Smith, John")).toBe("a:smith");
    expect(authorTerm("Martin Luther King Jr.")).toBe("a:king");
    expect(authorTerm("  ")).toBeNull();
  });

  it("extracts venue tokens without stopwords or years", () => {
    expect(venueTerms("Proceedings of NeurIPS 2023")).toEqual(["v:proceedings", "v:neurips"]);
    expect(venueTerms("Findings of the ACL: EMNLP 2020")).toEqual([
      "v:findings",
      "v:acl",
      "v:emnlp",
    ]);
  });
});

describe("properties", () => {
  const anyText = fc.oneof(
    fc.string({ unit: "grapheme", maxLength: 200 }),
    fc.string({ unit: "binary", maxLength: 200 }),
    fc
      .array(fc.constantFrom("GPT-4", "U-Net", "the", "BERT's", "1.5B", ".", "-", " ", "LLMs", "é"))
      .map((a) => a.join(" ")),
  );

  it("never throws and returns well-formed tokens", () => {
    fc.assert(
      fc.property(anyText, (text) => {
        const src = text.normalize("NFC");
        for (const t of analyze(text)) {
          expect(t.term.length).toBeGreaterThan(0);
          expect(t.start).toBeGreaterThanOrEqual(0);
          expect(t.end).toBeLessThanOrEqual(src.length);
          expect(t.start).toBeLessThan(t.end);
        }
      }),
      { numRuns: 2000 },
    );
  });

  it("is deterministic", () => {
    fc.assert(
      fc.property(anyText, (text) => {
        expect(terms(text)).toEqual(terms(text));
      }),
    );
  });

  it("folding is idempotent", () => {
    fc.assert(
      fc.property(fc.string({ unit: "grapheme", maxLength: 50 }), (w) => {
        expect(fold(fold(w))).toBe(fold(w));
      }),
      { numRuns: 2000 },
    );
  });

  it("emits only folded, stopword-free unigrams", () => {
    fc.assert(
      fc.property(anyText, (text) => {
        for (const t of analyze(text)) {
          if (t.kind === "bigram") continue;
          expect(t.term).toBe(t.term.toLowerCase());
          expect(t.term).not.toMatch(/[\s']/u);
          const accents = [...t.term.normalize("NFD")].filter((ch) => {
            const cp = ch.codePointAt(0) ?? 0;
            return cp >= 0x300 && cp <= 0x36f;
          });
          expect(accents).toEqual([]);
        }
      }),
    );
  });

  it("is case-insensitive for lowercase-equivalent text without acronyms", () => {
    fc.assert(
      fc.property(fc.stringMatching(/^[a-z][a-z ]{0,40}$/), (text) => {
        const title = text.replace(/\b[a-z]/g, (c) => c.toUpperCase());
        expect(of(title, "word")).toEqual(of(text, "word"));
      }),
    );
  });
});

describe("golden snapshot (200 real arXiv abstracts)", () => {
  it(`matches the recorded output of ${TOKENIZER_VERSION}`, async () => {
    const { papers } = JSON.parse(
      readFileSync(new URL("./fixtures/arxiv-200.json", import.meta.url), "utf8"),
    ) as { papers: { id: string; title: string; abstract: string }[] };
    expect(papers).toHaveLength(200);
    const lines = [
      `# ${TOKENIZER_VERSION}`,
      "# If this snapshot changes, the index changes: bump TOKENIZER_VERSION in src/version.ts.",
    ];
    for (const p of papers) {
      lines.push(`${p.id}\tT\t${terms(p.title).join(" ")}`);
      lines.push(`${p.id}\tA\t${terms(p.abstract).join(" ")}`);
    }
    await expect(`${lines.join("\n")}\n`).toMatchFileSnapshot("./__snapshots__/golden.txt");
  });
});
