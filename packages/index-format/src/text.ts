import { type ByteReader, type ByteWriter, readVarint, writeVarint } from "@rpde/codecs";
import { check } from "./errors.js";

// The Worker, the browser and Node all provide these; declared here so the package
// compiles against plain ES2023 without DOM or Node typings.
declare const TextEncoder: new () => { encode(s: string): Uint8Array };
declare const TextDecoder: new (
  label: string,
  options: { fatal: boolean },
) => { decode(b: Uint8Array): string };

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: true });

/** Strings are varint-length-prefixed UTF-8, NFC-normalised by the writer (§3). */
export function writeString(w: ByteWriter, s: string): void {
  const b = encoder.encode(s.normalize("NFC"));
  writeVarint(w, b.length);
  w.bytes(b);
}

export function readString(r: ByteReader): string {
  const n = readVarint(r);
  check(r.pos + n <= r.bytes.length, "string runs past end");
  const s = decoder.decode(r.bytes.subarray(r.pos, r.pos + n));
  r.pos += n;
  return s;
}

/** UTF-8 bytes of a string, without a length prefix. */
export function utf8Encode(s: string): Uint8Array {
  return encoder.encode(s);
}

/** Strict UTF-8 decode: malformed bytes throw instead of becoming U+FFFD. */
export function utf8Decode(b: Uint8Array): string {
  return decoder.decode(b);
}
