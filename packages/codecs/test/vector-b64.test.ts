import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  decodeBase64,
  decodeVectorB64,
  encodeBase64,
  encodeF16Array,
  encodeVectorB64,
  f16ToF32,
} from "../src/index.js";

describe("base64", () => {
  it("matches RFC 4648 test vectors", () => {
    const vectors: [string, string][] = [
      ["", ""],
      ["f", "Zg=="],
      ["fo", "Zm8="],
      ["foo", "Zm9v"],
      ["foob", "Zm9vYg=="],
      ["fooba", "Zm9vYmE="],
      ["foobar", "Zm9vYmFy"],
    ];
    for (const [raw, b64] of vectors) {
      const bytes = Uint8Array.from(raw, (c) => c.charCodeAt(0));
      expect(encodeBase64(bytes)).toBe(b64);
      expect([...decodeBase64(b64)]).toEqual([...bytes]);
    }
  });

  it("round-trips any bytes", () => {
    fc.assert(
      fc.property(fc.uint8Array({ maxLength: 300 }), (b) => {
        expect([...decodeBase64(encodeBase64(b))]).toEqual([...b]);
      }),
    );
  });

  it("rejects malformed input", () => {
    for (const bad of ["Zg=", "Z===", "Zm9%", "Zg==Zg==", "é123"]) {
      expect(() => decodeBase64(bad), bad).toThrow(RangeError);
    }
  });
});

describe("vector base64", () => {
  it("round-trips through float16 exactly", () => {
    fc.assert(
      fc.property(fc.array(fc.float({ min: -4, max: 4, noNaN: true }), { maxLength: 64 }), (xs) => {
        const back = decodeVectorB64(encodeVectorB64(xs), xs.length);
        expect(Array.from(back)).toEqual(Array.from(encodeF16Array(xs), f16ToF32));
      }),
    );
  });

  it("is little-endian float16 (2 KiB for 1024 dims)", () => {
    expect(encodeVectorB64([1])).toBe(encodeBase64(Uint8Array.of(0x00, 0x3c)));
    expect(decodeBase64(encodeVectorB64(new Float32Array(1024))).length).toBe(2048);
  });

  it("rejects a wrong length", () => {
    expect(() => decodeVectorB64(encodeVectorB64([1, 2]), 3)).toThrow(RangeError);
  });
});
