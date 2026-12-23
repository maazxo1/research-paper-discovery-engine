import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { analyze } from "../src/analyze.js";
import { stem } from "../src/stem.js";
import { identityStem, sStem } from "../src/stem-variants.js";

const fixture = (name: string): string[] =>
  readFileSync(new URL(`./fixtures/snowball/${name}`, import.meta.url), "utf8")
    .split("\n")
    .filter((w: string) => w.length > 0);

describe("Snowball English stemmer", () => {
  it("matches the official snowball-data vocabulary exactly", () => {
    const voc = fixture("voc.txt");
    const out = fixture("output.txt");
    expect(voc.length).toBe(out.length);
    expect(voc.length).toBeGreaterThan(40_000);
    const mismatches: string[] = [];
    for (let i = 0; i < voc.length; i++) {
      const got = stem(voc[i] as string);
      if (got !== out[i]) mismatches.push(`${voc[i]} -> ${got} (expected ${out[i]})`);
    }
    expect(mismatches.slice(0, 20)).toEqual([]);
    expect(mismatches.length).toBe(0);
  });

  it("stems the scientific vocabulary we care about sensibly", () => {
    expect(stem("networks")).toBe("network");
    expect(stem("retrieval")).toBe("retriev");
    expect(stem("retrieving")).toBe("retriev");
    expect(stem("embeddings")).toBe("embed");
    expect(stem("transformers")).toBe("transform");
    expect(stem("generalization")).toBe("general");
    expect(stem("biology")).toBe("biolog");
    expect(stem("biologist")).toBe("biolog");
  });
});

describe("ablation stemmers", () => {
  it("S-stemmer conflates plurals only (Harman 1991)", () => {
    const cases: [string, string][] = [
      ["queries", "query"],
      ["studies", "study"],
      ["species", "specy"], // rule 1 fires: the S-stemmer is deliberately crude
      ["indices", "indice"],
      ["toes", "toe"],
      ["trees", "tree"],
      ["models", "model"],
      ["corpus", "corpus"],
      ["class", "class"],
      ["retrieval", "retrieval"],
      ["networks", "network"],
    ];
    for (const [w, s] of cases) expect(sStem(w), w).toBe(s);
  });

  it("the analyzer uses a custom stemmer for a-z words only", () => {
    const t = (text: string, stemmer?: (w: string) => string) =>
      analyze(text, stemmer ? { stemmer } : {}).map((x) => x.term);
    expect(t("retrieving networks")).toEqual(["retriev", "network", "retriev network"]);
    expect(t("retrieving networks", identityStem)).toEqual([
      "retrieving",
      "networks",
      "retrieving networks",
    ]);
    expect(t("retrieving networks", sStem)).toEqual([
      "retrieving",
      "network",
      "retrieving network",
    ]);
    // Digits and non-Latin words are never stemmed, whatever the stemmer.
    expect(t("2024 αβγ", () => "X")).toEqual(["2024", "αβγ", "2024 αβγ"]);
  });
});
