import { ByteReader, ByteWriter, deflateRecord, inflateRecord } from "@rpde/codecs";
import { BLOCK_DOCS, type Kind } from "./constants.js";
import { check, guard } from "./errors.js";
import { openFile, type ReadOptions, writeFile } from "./header.js";

/**
 * The block container shared by the card store (kind 17) and the doc store (kind 1),
 * doc 04 §5. Payload: `u32 offsets[n+1]` (compressed byte offsets into the record area),
 * `u32 raw_len[n]`, then the records, each raw-deflated on its own so a reader inflates only
 * the few it needs into pre-sized buffers (ADR-021).
 */
export function writeBlockStore(kind: Kind, records: readonly Uint8Array[]): Uint8Array {
  if (records.length > BLOCK_DOCS)
    throw new RangeError(`block holds at most ${BLOCK_DOCS} records`);
  const compressed = records.map((r) => deflateRecord(r));
  const w = new ByteWriter();
  let off = 0;
  w.u32(0);
  for (const c of compressed) {
    off += c.length;
    w.u32(off);
  }
  for (const r of records) w.u32(r.length);
  for (const c of compressed) w.bytes(c);
  return writeFile(kind, records.length, w.finish());
}

export class BlockStoreReader {
  readonly count: number;
  private readonly payload: Uint8Array;
  private readonly dataStart: number;

  constructor(file: Uint8Array, kind: Kind, opts: ReadOptions = {}) {
    const { header, payload } = openFile(file, kind, opts);
    const n = header.itemCount;
    check(n <= BLOCK_DOCS, `block item_count ${n} over ${BLOCK_DOCS}`);
    this.count = n;
    this.payload = payload;
    this.dataStart = 4 * (n + 1) + 4 * n;
    check(this.dataStart <= payload.length, "block tables run past end");
    const r = new ByteReader(payload);
    let prev = r.u32();
    check(prev === 0, "first offset must be 0");
    for (let i = 0; i < n; i++) {
      const next = r.u32();
      check(next >= prev, "offsets not ascending");
      prev = next;
    }
    check(this.dataStart + prev === payload.length, "record area length mismatch");
  }

  private u32(at: number): number {
    const p = this.payload;
    return (
      ((p[at] as number) |
        ((p[at + 1] as number) << 8) |
        ((p[at + 2] as number) << 16) |
        ((p[at + 3] as number) << 24)) >>>
      0
    );
  }

  /** Uncompressed length of record `i`. */
  rawLength(i: number): number {
    check(Number.isInteger(i) && i >= 0 && i < this.count, `record ${i} out of range`);
    return this.u32(4 * (this.count + 1) + 4 * i);
  }

  /** Inflate record `i` (bytes owned by the caller). */
  record(i: number): Uint8Array {
    const rawLen = this.rawLength(i);
    const start = this.dataStart + this.u32(4 * i);
    const end = this.dataStart + this.u32(4 * (i + 1));
    return guard(`record ${i}`, () => inflateRecord(this.payload.subarray(start, end), rawLen));
  }
}
