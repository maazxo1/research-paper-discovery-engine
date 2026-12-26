import { Kind } from "./constants.js";
import { check } from "./errors.js";
import { openFile, type ReadOptions, writeFile } from "./header.js";

/**
 * `feat/prior.bin` (doc 04 §6.1, ADR-047): one 4-bit citation level per document, low nibble
 * first. A file of its own, because the feature chunks load a few per request: a boost read
 * from them would favour whichever papers a fresh isolate happened to load first.
 */
export function writePrior(levels: Uint8Array): Uint8Array {
  const out = new Uint8Array(Math.ceil(levels.length / 2));
  levels.forEach((l, i) => {
    if (l > 15) throw new RangeError(`prior level ${l}`);
    out[i >> 1] = (out[i >> 1] as number) | (i & 1 ? l << 4 : l);
  });
  return writeFile(Kind.prior, levels.length, out);
}

export class PriorLevels {
  readonly n: number;
  private readonly d: Uint8Array;

  constructor(file: Uint8Array, opts: ReadOptions = {}) {
    const { header, payload } = openFile(file, Kind.prior, opts);
    check(
      payload.length === Math.ceil(header.itemCount / 2),
      "prior: size does not match the count",
    );
    this.n = header.itemCount;
    this.d = payload;
  }

  /** 0..15 */
  level(doc: number): number {
    if (!Number.isInteger(doc) || doc < 0 || doc >= this.n) throw new RangeError(`prior: ${doc}`);
    const b = this.d[doc >> 1] as number;
    return doc & 1 ? b >> 4 : b & 15;
  }
}
