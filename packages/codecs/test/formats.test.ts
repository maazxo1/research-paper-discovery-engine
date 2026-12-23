import { readFileSync } from "node:fs";
import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  decodeF16Array,
  deflateRecord,
  encodeF16Array,
  f16ToF32,
  f32ToF16,
  getBit,
  inflateRecord,
  packBits,
  termHash,
  termPack,
  unpackBits,
  utf8Encode,
  xxh32,
  xxh64,
} from "../src/index.js";

interface Vectors {
  xxh32: [number, string, string][];
  xxh64: [number, string, string][];
}

/** xxHash tests/sanity_test.c fillTestBuffer(): the buffer the official vectors hash. */
function sanityBuffer(size: number): Uint8Array {
  const buf = new Uint8Array(size);
  let gen = 2654435761n;
  for (let i = 0; i < size; i++) {
    buf[i] = Number(gen >> 56n);
    gen = (gen * 11400714785074694797n) & 0xffffffffffffffffn;
  }
  return buf;
}

describe("xxhash (official sanity vectors)", () => {
  const v = JSON.parse(
    readFileSync(new URL("./fixtures/xxhash-vectors.json", import.meta.url), "utf8"),
  ) as Vectors;
  const buf = sanityBuffer(4096 + 64 + 1);

  it("xxh32 matches all vectors", () => {
    expect(v.xxh32.length).toBeGreaterThan(1000);
    for (const [len, seed, want] of v.xxh32) {
      const got = xxh32(buf.subarray(0, len), Number.parseInt(seed, 16));
      expect(got.toString(16).toUpperCase().padStart(8, "0"), `len ${len} seed ${seed}`).toBe(want);
    }
  });

  it("xxh64 matches all vectors", () => {
    expect(v.xxh64.length).toBeGreaterThan(1000);
    for (const [len, seed, want] of v.xxh64) {
      const got = xxh64(buf.subarray(0, len), BigInt(`0x${seed}`));
      expect(got.toString(16).toUpperCase().padStart(16, "0"), `len ${len} seed ${seed}`).toBe(
        want,
      );
    }
  });

  it("hashes terms as UTF-8", () => {
    expect(termHash("")).toBe(0xef46db3751d8e999n);
    expect(termHash("retriev")).toBe(xxh64(new TextEncoder().encode("retriev")));
    fc.assert(
      fc.property(fc.string({ unit: "binary", maxLength: 40 }), (s) => {
        expect(utf8Encode(s)).toEqual(new TextEncoder().encode(s));
      }),
      { numRuns: 2000 },
    );
  });

  it("assigns packs in range and rejects bad pack counts", () => {
    fc.assert(
      fc.property(fc.string(), fc.integer({ min: 1, max: 100_000 }), (t, n) => {
        const p = termPack(t, n);
        expect(p).toBeGreaterThanOrEqual(0);
        expect(p).toBeLessThan(n);
      }),
    );
    expect(() => termPack("x", 0)).toThrow(RangeError);
  });
});

describe("f16", () => {
  it("round-trips every f16 bit pattern", () => {
    for (let h = 0; h < 0x10000; h++) {
      const x = f16ToF32(h);
      if (Number.isNaN(x)) {
        expect(Number.isNaN(f16ToF32(f32ToF16(x)))).toBe(true);
        continue;
      }
      expect(f32ToF16(x)).toBe(h);
    }
  });

  it("rounds to nearest, ties to even, at every midpoint", () => {
    for (let h = 0; h < 0x7bff; h++) {
      const lo = f16ToF32(h);
      const hi = f16ToF32(h + 1);
      const mid = (lo + hi) / 2; // exact in f32: at most 12 significant bits
      expect(f32ToF16(mid)).toBe(h % 2 === 0 ? h : h + 1);
      expect(f32ToF16(-mid)).toBe((h % 2 === 0 ? h : h + 1) | 0x8000);
      const span = hi - lo;
      expect(f32ToF16(mid - span / 8)).toBe(h);
      expect(f32ToF16(mid + span / 8)).toBe(h + 1);
    }
  });

  it("handles the edges like numpy", () => {
    expect(f32ToF16(1)).toBe(0x3c00);
    expect(f32ToF16(65504)).toBe(0x7bff);
    expect(f32ToF16(65520)).toBe(0x7c00); // tie between max and the next step rounds to inf
    expect(f32ToF16(1e9)).toBe(0x7c00);
    expect(f32ToF16(-0)).toBe(0x8000);
    expect(f32ToF16(2 ** -24)).toBe(1);
    expect(f32ToF16(2 ** -25)).toBe(0); // tie with zero rounds to even (zero)
    expect(f32ToF16(1e-30)).toBe(0);
    expect(f32ToF16(Number.POSITIVE_INFINITY)).toBe(0x7c00);
  });

  it("encodes and decodes arrays", () => {
    const xs = [0.5, -1.25, 3.140625, 0];
    expect([...decodeF16Array(encodeF16Array(xs))]).toEqual(xs);
  });
});

describe("bitset", () => {
  it("round-trips LSB-first", () => {
    fc.assert(
      fc.property(fc.array(fc.boolean(), { maxLength: 300 }), (bits) => {
        const packed = packBits(bits);
        expect(packed.length).toBe(Math.ceil(bits.length / 8));
        expect([...unpackBits(packed, bits.length)]).toEqual(bits.map((b) => (b ? 1 : 0)));
      }),
    );
    expect([...packBits([1, 0, 0, 0, 0, 0, 0, 0, 1])]).toEqual([1, 1]);
    expect(getBit(new Uint8Array([0x80]), 7)).toBe(1);
    expect(getBit(new Uint8Array(0), 99)).toBe(0);
  });
});

describe("per-record deflate", () => {
  it("round-trips any bytes and is deterministic", () => {
    fc.assert(
      fc.property(fc.uint8Array({ maxLength: 4000 }), (raw) => {
        const z = deflateRecord(raw);
        expect(deflateRecord(raw)).toEqual(z);
        expect(inflateRecord(z, raw.length)).toEqual(raw);
      }),
    );
  });

  it("rejects a wrong length and corrupt input", () => {
    const raw = new Uint8Array(500).map((_, i) => i % 7);
    const z = deflateRecord(raw);
    expect(() => inflateRecord(z, 499)).toThrow();
    expect(() => inflateRecord(z, 501)).toThrow(RangeError);
    expect(() => inflateRecord(Uint8Array.from([0xff, 0xff, 0xff]), 10)).toThrow();
  });
});
