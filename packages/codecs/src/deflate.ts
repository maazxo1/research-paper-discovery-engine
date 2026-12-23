/**
 * Per-record raw deflate (doc 04 §5, ADR-021). Both directions use fflate (MIT, pure JS)
 * so output is identical on every platform and Node version: the builder's determinism
 * check requires byte-identical rebuilds, which zlib does not promise across versions.
 *
 * Reading always inflates into a buffer pre-sized from the record's stored raw length:
 * 25 card records take ~0.11 ms that way vs ~1.0 ms with a growing buffer and ~1.8 ms via
 * DecompressionStream (bench: tools/bench/src/bench-inflate.ts).
 */
import { deflateSync, inflateSync } from "fflate";

/** Compress one record (level 9: written once, read many times). */
export function deflateRecord(raw: Uint8Array): Uint8Array {
  return deflateSync(raw, { level: 9 });
}

/**
 * Inflate one record whose uncompressed length is `rawLength`. Throws on corrupt input or
 * a length mismatch, so a damaged file is detected rather than half-read.
 */
export function inflateRecord(compressed: Uint8Array, rawLength: number): Uint8Array {
  // One spare byte: fflate silently truncates when `out` is too small, so a stored length
  // that is too short would otherwise go unnoticed. Filling the spare byte means overrun.
  const out = new Uint8Array(rawLength + 1);
  const got = inflateSync(compressed, { out });
  if (got.length !== rawLength) {
    throw new RangeError(`inflated ${got.length}+ bytes, expected ${rawLength}`);
  }
  return got.subarray(0, rawLength);
}
