import { describe, expect, it } from "vitest";
import { binarize, f32ToF16, quantizeI8 } from "../src/index.js";

/**
 * Cross-language parity: these TypeScript outputs are pinned in a JSON file that the Python
 * pipeline's tests (pipeline/tests/test_vectors.py) check its own encoders against, so the
 * index the pipeline writes is exactly what the Worker decodes. Inputs include exact .5 ties
 * (JS Math.round rounds them up; numpy's round would round half to even).
 */
function vectors(): number[][] {
  let seed = 12345;
  const rnd = (): number => {
    seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
    return seed / 2 ** 32 - 0.5;
  };
  const out: number[][] = [
    [127, 63.5, -63.5, 0.5, -0.5, 1.5, -1.5, 0, 2.5, -2.5],
    [0, 0, 0, 0],
    [-1e-9, 1e-9, 0, 1e-30], // no -0: JSON cannot represent it (f16 unit tests cover it)
  ];
  for (let v = 0; v < 6; v++) out.push(Array.from({ length: 64 }, rnd));
  return out;
}

describe("codecs ↔ pipeline parity fixture", () => {
  it("matches the committed fixture", async () => {
    const cases = vectors().map((v) => {
      const q = new Int8Array(v.length);
      const scale = quantizeI8(v, q);
      const words = new Uint32Array(Math.ceil(v.length / 32));
      binarize(v, words);
      const bytes = new Uint8Array(words.buffer);
      return {
        v,
        i8: [...q],
        scale,
        code_bytes: [...bytes.subarray(0, Math.ceil(v.length / 8))],
        f16: v.map((x) => f32ToF16(x)),
      };
    });
    await expect(`${JSON.stringify({ cases }, null, 1)}\n`).toMatchFileSnapshot(
      "../../../pipeline/tests/fixtures/codecs-parity.json",
    );
  });
});
