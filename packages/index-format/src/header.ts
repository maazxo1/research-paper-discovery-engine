import { ByteWriter, deflateRecord, inflateRecord, xxh32 } from "@rpde/codecs";
import { FLAG_DEFLATE, FORMAT_VERSION, HEADER_BYTES, type Kind, MAGIC } from "./constants.js";
import { check, guard } from "./errors.js";

/** Upper bound on an uncompressed payload, so a corrupt header cannot force a huge allocation. */
const MAX_RAW_BYTES = 64 * 1024 * 1024;

export interface FileHeader {
  readonly kind: Kind;
  readonly formatVersion: number;
  readonly flags: number;
  readonly itemCount: number;
  readonly payloadLen: number;
  readonly rawLen: number;
  readonly checksum: number;
  readonly reserved: number;
}

export interface ReadOptions {
  /**
   * Verify the xxHash32 payload checksum. The builder's validation, the tests and the
   * browser verify; the Worker skips it on the search path (~2 ms CPU per MB it would cost)
   * and relies on bounds-checked decoding instead (doc 04 §3.1).
   */
  readonly verify?: boolean;
}

export interface OpenedFile {
  readonly header: FileHeader;
  /** The uncompressed payload (a view into the file unless it was deflated). */
  readonly payload: Uint8Array;
}

/**
 * The checksum covers header bytes 0–23 (magic, kind, version, flags, item_count, lengths)
 * and the payload exactly as stored (compressed or not), so with verification on, any
 * flipped bit anywhere in a file is detected, including unused padding bits of a deflate
 * stream, and corruption is caught before inflating.
 */
function checksumOf(head24: Uint8Array, stored: Uint8Array): number {
  const all = new Uint8Array(24 + stored.length);
  all.set(head24.subarray(0, 24));
  all.set(stored, 24);
  return xxh32(all);
}

/** Wrap a payload in the 32-byte common header (§3.1). */
export function writeFile(
  kind: Kind,
  itemCount: number,
  payload: Uint8Array,
  opts: { deflate?: boolean } = {},
): Uint8Array {
  const stored = opts.deflate === true ? deflateRecord(payload) : payload;
  const w = new ByteWriter(HEADER_BYTES + stored.length);
  w.bytes(MAGIC);
  w.u16(kind);
  w.u16(FORMAT_VERSION);
  w.u32(opts.deflate === true ? FLAG_DEFLATE : 0);
  w.u32(itemCount);
  w.u32(stored.length);
  w.u32(payload.length);
  w.u32(checksumOf(w.finish(), stored));
  w.u32(0);
  w.bytes(stored);
  return w.finish();
}

function u16(b: Uint8Array, i: number): number {
  return (b[i] as number) | ((b[i + 1] as number) << 8);
}

function u32(b: Uint8Array, i: number): number {
  return (
    ((b[i] as number) |
      ((b[i + 1] as number) << 8) |
      ((b[i + 2] as number) << 16) |
      ((b[i + 3] as number) << 24)) >>>
    0
  );
}

/** Parse the header only (no payload checks). */
export function readHeader(file: Uint8Array): FileHeader {
  check(file.length >= HEADER_BYTES, `file too short (${file.length} bytes)`);
  for (let i = 0; i < 4; i++) check(file[i] === MAGIC[i], "bad magic");
  return {
    kind: u16(file, 4) as Kind,
    formatVersion: u16(file, 6),
    flags: u32(file, 8),
    itemCount: u32(file, 12),
    payloadLen: u32(file, 16),
    rawLen: u32(file, 20),
    checksum: u32(file, 24),
    reserved: u32(file, 28),
  };
}

/** Validate the header against the expected kind and return the payload. */
export function openFile(file: Uint8Array, kind: Kind, opts: ReadOptions = {}): OpenedFile {
  const header = readHeader(file);
  check(header.kind === kind, `expected kind ${kind}, got ${header.kind}`);
  check(
    header.formatVersion >= FORMAT_VERSION - 1 && header.formatVersion <= FORMAT_VERSION,
    `unsupported format_version ${header.formatVersion}`,
  );
  check((header.flags & ~FLAG_DEFLATE) === 0, `unknown flags ${header.flags}`);
  check(header.reserved === 0, "reserved header field is not 0");
  check(file.length === HEADER_BYTES + header.payloadLen, "payload length mismatch");
  check(header.rawLen <= MAX_RAW_BYTES, `raw_len ${header.rawLen} over limit`);
  const stored = file.subarray(HEADER_BYTES);
  if (opts.verify === true) {
    check(checksumOf(file, stored) === header.checksum, "checksum mismatch");
  }
  const payload =
    (header.flags & FLAG_DEFLATE) !== 0
      ? guard("inflate payload", () => inflateRecord(stored, header.rawLen))
      : stored;
  check(payload.length === header.rawLen, "raw length mismatch");
  return { header, payload };
}
