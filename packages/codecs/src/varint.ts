import type { ByteReader, ByteWriter } from "./bytes.js";

/** Largest integer encodable by {@link writeVarint} (exact in IEEE-754 doubles). */
export const MAX_VARINT = Number.MAX_SAFE_INTEGER;

/**
 * Writes an unsigned LEB128 varint. Supports 0 ≤ v ≤ 2^53−1 (uses float math above 2^31
 * because JS bitwise operators truncate to 32 bits).
 */
export function writeVarint(w: ByteWriter, v: number): void {
  if (!Number.isInteger(v) || v < 0 || v > MAX_VARINT) {
    throw new RangeError(`writeVarint: invalid value ${v}`);
  }
  while (v >= 0x80) {
    w.u8((v % 0x80) | 0x80);
    v = Math.floor(v / 0x80);
  }
  w.u8(v);
}

/** Reads an unsigned LEB128 varint written by {@link writeVarint}. */
export function readVarint(r: ByteReader): number {
  let result = 0;
  let mul = 1;
  for (let i = 0; i < 8; i++) {
    const b = r.u8();
    result += (b & 0x7f) * mul;
    if (b < 0x80) return result;
    mul *= 0x80;
  }
  throw new RangeError("readVarint: varint longer than 8 bytes");
}

/** Zig-zag maps signed → unsigned so small magnitudes stay small (32-bit range). */
export function zigzagEncode(v: number): number {
  return ((v << 1) ^ (v >> 31)) >>> 0;
}

export function zigzagDecode(u: number): number {
  return (u >>> 1) ^ -(u & 1);
}
