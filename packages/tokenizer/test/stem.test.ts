import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { stem } from "../src/stem.js";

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
