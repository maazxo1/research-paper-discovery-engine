/** The partitioned builder against the in-memory reference, and its own building blocks. */
import { mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import { DEFAULT_LEXICAL, type LexDoc, type LexicalParams } from "../src/lexical.js";
import { FloatQuantile, LexicalBuilder, type LexicalBuildOptions } from "../src/lexical-build.js";
import { DiskSpill, MemorySpill, type Spill } from "../src/spill.js";
import { fixtureCorpus } from "./fixture.js";
import { type LexicalOutput, referenceLexical } from "./reference-lexical.js";

const SMALL: LexicalParams = {
  ...DEFAULT_LEXICAL,
  headCapBytes: 64,
  pruneThresholdDf: 400,
  pruneKeep: 300,
  bigramMinDf: 3,
  packP99Bytes: 16 * 1024,
  tailFileBytes: 4 * 1024,
};

function build(
  docs: readonly LexDoc[],
  p: LexicalParams,
  spill: Spill,
  o: LexicalBuildOptions,
): LexicalOutput {
  const b = new LexicalBuilder(p, spill, o);
  for (const d of docs) b.add(d);
  const packs: Uint8Array[] = [];
  const tails: Uint8Array[] = [];
  const stats = b.finish({
    pack: (i, bytes) => {
      expect(i).toBe(packs.push(bytes) - 1);
    },
    tail: (i, bytes) => {
      expect(i).toBe(tails.push(bytes) - 1);
    },
  });
  return { packs, tails, stats };
}

const same = (got: LexicalOutput, want: LexicalOutput): void => {
  expect(got.stats).toEqual(want.stats);
  expect(got.packs.map((b) => Buffer.from(b).toString("base64"))).toEqual(
    want.packs.map((b) => Buffer.from(b).toString("base64")),
  );
  expect(got.tails.map((b) => Buffer.from(b).toString("base64"))).toEqual(
    want.tails.map((b) => Buffer.from(b).toString("base64")),
  );
};

describe("LexicalBuilder", () => {
  const { docs } = fixtureCorpus();

  it.each([1, 4, 64])("writes the reference bytes with %i partitions", (partitions) => {
    const want = referenceLexical(docs, SMALL);
    expect(want.stats.nPruned).toBeGreaterThan(0);
    expect(want.tails.length).toBeGreaterThan(1);
    expect(want.stats.nTermsDroppedBigrams).toBeGreaterThan(0);
    same(build(docs, SMALL, new MemorySpill(), { partitions }), want);
  });

  it("writes the same bytes through a disk spill with a tiny buffer, and cleans up", () => {
    const dir = mkdtempSync(join(tmpdir(), "rpde-spill-"));
    try {
      const spill = new DiskSpill(join(dir, "s"));
      const got = build(docs, SMALL, spill, { partitions: 4, bufferBytes: 160 });
      expect(readdirSync(join(dir, "s"))).toEqual([]); // every blob was dropped when used up
      spill.close();
      expect(readdirSync(dir)).toEqual([]);
      same(got, referenceLexical(docs, SMALL));
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("handles an empty corpus and documents without terms like the reference", () => {
    const empty: LexDoc = { title: "", abstract: "", authors: [], venue: "" };
    same(build([], SMALL, new MemorySpill(), {}), referenceLexical([], SMALL));
    same(build([empty], SMALL, new MemorySpill(), {}), referenceLexical([empty], SMALL));
  });

  it("rejects a partition count that is not a power of two, and use after finish", () => {
    expect(() => new LexicalBuilder(SMALL, new MemorySpill(), { partitions: 3 })).toThrow(/power/);
    const b = new LexicalBuilder(SMALL, new MemorySpill());
    b.finish({ pack: () => {}, tail: () => {} });
    expect(() => b.add(docs[0] as LexDoc)).toThrow(/finished/);
  });
});

describe("FloatQuantile", () => {
  it("is exactly the sorted element, however the values are split into blocks", () => {
    fc.assert(
      fc.property(
        fc.array(
          fc.array(fc.float({ min: 0, noNaN: true, noDefaultInfinity: true }), { minLength: 1 }),
          { minLength: 1, maxLength: 5 },
        ),
        fc.double({ min: 0, max: 1, noNaN: true }),
        (blocks, q) => {
          const arrays = blocks.map((b) => Float32Array.from(b, Math.abs));
          const fq = new FloatQuantile();
          for (const a of arrays) fq.add(a);
          const sorted = Float32Array.from(arrays.flatMap((a) => [...a])).sort();
          const rank = Math.floor(q * (sorted.length - 1));
          expect(fq.at(rank, arrays)).toBe(sorted[rank]);
        },
      ),
    );
  });

  it("refuses NaN, negative and infinite values", () => {
    for (const bad of [Number.NaN, -1, Number.POSITIVE_INFINITY]) {
      expect(() => new FloatQuantile().add(Float32Array.of(bad))).toThrow(/finite/);
    }
  });
});
