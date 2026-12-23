import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  ByteReader,
  ByteWriter,
  decodeBP128,
  deltaEncode,
  dotI8,
  encodeBP128,
  hamming,
  popcount32,
  prefixSum,
  quantizeI8,
  readVarint,
  writeVarint,
  zigzagDecode,
  zigzagEncode,
} from "../src/index.js";

const u32 = fc.integer({ min: 0, max: 0xffffffff });

describe("varint", () => {
  it("round-trips any safe unsigned integer", () => {
    fc.assert(
      fc.property(fc.array(fc.integer({ min: 0, max: Number.MAX_SAFE_INTEGER })), (vals) => {
        const w = new ByteWriter();
        for (const v of vals) writeVarint(w, v);
        const r = new ByteReader(w.finish());
        expect(vals.map(() => readVarint(r))).toEqual(vals);
        expect(r.pos).toBe(w.length);
      }),
    );
  });

  it("rejects negative and non-integer values", () => {
    const w = new ByteWriter();
    expect(() => writeVarint(w, -1)).toThrow(RangeError);
    expect(() => writeVarint(w, 1.5)).toThrow(RangeError);
  });

  it("fails on truncated input instead of hanging", () => {
    expect(() => readVarint(new ByteReader(new Uint8Array([0x80, 0x80])))).toThrow(RangeError);
  });

  it("zigzag round-trips 32-bit signed integers", () => {
    fc.assert(
      fc.property(fc.integer({ min: -(2 ** 31), max: 2 ** 31 - 1 }), (v) => {
        expect(zigzagDecode(zigzagEncode(v))).toBe(v);
      }),
    );
  });
});

describe("BP128", () => {
  const roundTrip = (vals: number[]) => {
    const w = new ByteWriter();
    encodeBP128(vals, w);
    const bytes = w.finish();
    const out = new Uint32Array(vals.length);
    const end = decodeBP128(bytes, 0, vals.length, out);
    expect(end).toBe(bytes.length);
    expect(Array.from(out)).toEqual(vals);
  };

  it("round-trips arbitrary u32 arrays of any length", () => {
    fc.assert(fc.property(fc.array(u32, { maxLength: 700 }), roundTrip));
  });

  it("round-trips small values (narrow bit widths, fast path)", () => {
    fc.assert(
      fc.property(
        fc.array(fc.integer({ min: 0, max: 300 }), { minLength: 128, maxLength: 1000 }),
        roundTrip,
      ),
    );
  });

  it("handles all-zero groups (b = 0) and every bit width", () => {
    roundTrip(new Array(256).fill(0));
    for (let b = 1; b <= 32; b++) {
      const max = b === 32 ? 0xffffffff : 2 ** b - 1;
      roundTrip(Array.from({ length: 128 }, (_, i) => (i === 0 ? max : i % (max + 1))));
    }
  });

  it("uses exactly 1 + 16·b bytes per full group", () => {
    const w = new ByteWriter();
    encodeBP128(
      Array.from({ length: 128 }, (_, i) => i),
      w,
    ); // max 127 → b = 7
    expect(w.length).toBe(1 + 16 * 7);
  });

  it("decodes at an offset into an output offset", () => {
    const w = new ByteWriter();
    w.u8(0xaa); // junk prefix
    encodeBP128([5, 6, 7], w);
    const out = new Uint32Array(5);
    decodeBP128(w.finish(), 1, 3, out, 2);
    expect(Array.from(out)).toEqual([0, 0, 5, 6, 7]);
  });

  it("delta + prefixSum are inverses for ascending lists", () => {
    fc.assert(
      fc.property(fc.uniqueArray(fc.integer({ min: 0, max: 5_000_000 })), (vals) => {
        const sorted = Uint32Array.from(vals.sort((a, b) => a - b));
        const copy = Uint32Array.from(sorted);
        deltaEncode(copy);
        prefixSum(copy, 0, copy.length);
        expect(copy).toEqual(sorted);
      }),
    );
  });
});

describe("vector kernels", () => {
  const naivePop = (x: number) =>
    x
      .toString(2)
      .split("")
      .filter((c) => c === "1").length;

  it("popcount32 matches a naive count", () => {
    fc.assert(
      fc.property(u32, (x) => {
        expect(popcount32(x)).toBe(naivePop(x));
      }),
    );
  });

  it("hamming matches a naive count", () => {
    fc.assert(
      fc.property(
        fc.array(u32, { minLength: 32, maxLength: 32 }),
        fc.array(u32, { minLength: 32, maxLength: 32 }),
        (a, b) => {
          const expected = a.reduce((s, x, i) => s + naivePop((x ^ (b[i] as number)) >>> 0), 0);
          expect(hamming(Uint32Array.from(a), 0, Uint32Array.from(b), 0, 32)).toBe(expected);
        },
      ),
    );
  });

  it("int8 quantisation preserves dot products approximately", () => {
    fc.assert(
      fc.property(
        fc.array(fc.float({ min: -1, max: 1, noNaN: true }), { minLength: 64, maxLength: 64 }),
        fc.array(fc.float({ min: -1, max: 1, noNaN: true }), { minLength: 64, maxLength: 64 }),
        (a, b) => {
          const qa = new Int8Array(64);
          const qb = new Int8Array(64);
          const sa = quantizeI8(a, qa);
          const sb = quantizeI8(b, qb);
          const exact = a.reduce((s, x, i) => s + x * (b[i] as number), 0);
          const approx = dotI8(qa, 0, qb, 0, 64) * sa * sb;
          expect(Math.abs(exact - approx)).toBeLessThan(0.1);
        },
      ),
    );
  });
});

describe("BP128 bounds", () => {
  it("throws instead of reading past the end", () => {
    const w = new ByteWriter();
    encodeBP128(
      Array.from({ length: 300 }, (_, i) => i * 3),
      w,
    );
    const bytes = w.finish();
    const out = new Uint32Array(300);
    expect(decodeBP128(bytes, 0, 300, out)).toBe(bytes.length);
    for (const cut of [0, 1, 10, bytes.length - 1]) {
      expect(() => decodeBP128(bytes.subarray(0, cut), 0, 300, out)).toThrow(RangeError);
    }
    expect(() => decodeBP128(bytes, 0, 301, out)).toThrow(RangeError);
  });
});
