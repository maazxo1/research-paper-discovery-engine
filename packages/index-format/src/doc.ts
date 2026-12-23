import { ByteReader, ByteWriter, readVarint, writeVarint } from "@rpde/codecs";
import { BlockStoreReader, writeBlockStore } from "./blockstore.js";
import { Kind } from "./constants.js";
import { check, guard } from "./errors.js";
import type { ReadOptions } from "./header.js";
import { readString, writeString } from "./text.js";

export interface DocAuthor {
  /** Entity id of the author (`ent/a*.bin`), 0xFFFFFFFF when unknown. */
  readonly entityId: number;
  readonly name: string;
}

/** The full record behind the paper page (doc 04 §5.2). */
export interface DocRecord {
  /** Numeric part of the OpenAlex work id (`W123` → 123); 0 when none. */
  readonly openalexId: number;
  readonly title: string;
  readonly abstract: string;
  /** The first 10 authors; `nAuthors` is the full count. */
  readonly authors: readonly DocAuthor[];
  readonly nAuthors: number;
  readonly venueName: string;
  readonly doi: string;
  readonly arxivId: string;
  readonly oaUrl: string;
  /** `YYYY-MM-DD`, or empty when unknown. */
  readonly pubDate: string;
  readonly nRefsExternal: number;
}

export const DOC_MAX_AUTHORS = 10;
const DATE = /^(\d{4}-\d{2}-\d{2})?$/;

export function encodeDoc(d: DocRecord): Uint8Array {
  if (!Number.isSafeInteger(d.openalexId) || d.openalexId < 0)
    throw new RangeError("doc: openalexId");
  if (d.authors.length > DOC_MAX_AUTHORS || d.authors.length > d.nAuthors) {
    throw new RangeError("doc: at most 10 authors, and no more than nAuthors");
  }
  if (!DATE.test(d.pubDate)) throw new RangeError(`doc: pubDate ${d.pubDate}`);
  const w = new ByteWriter(1024);
  w.u32(d.openalexId % 2 ** 32);
  w.u32(Math.floor(d.openalexId / 2 ** 32));
  writeString(w, d.title);
  writeString(w, d.abstract);
  writeVarint(w, d.authors.length);
  for (const a of d.authors) {
    w.u32(a.entityId);
    writeString(w, a.name);
  }
  writeVarint(w, d.nAuthors);
  writeString(w, d.venueName);
  writeString(w, d.doi);
  writeString(w, d.arxivId);
  writeString(w, d.oaUrl);
  writeString(w, d.pubDate);
  writeVarint(w, d.nRefsExternal);
  return w.finish().slice();
}

export function decodeDoc(bytes: Uint8Array): DocRecord {
  return guard("doc", () => {
    const r = new ByteReader(bytes);
    const lo = r.u32();
    const hi = r.u32();
    check(hi < 2 ** 21, "doc: openalexId over 2^53");
    const openalexId = hi * 2 ** 32 + lo;
    const title = readString(r);
    const abstract = readString(r);
    const shown = readVarint(r);
    check(shown <= DOC_MAX_AUTHORS, "doc: author count");
    const authors: DocAuthor[] = [];
    for (let i = 0; i < shown; i++) {
      const entityId = r.u32();
      authors.push({ entityId, name: readString(r) });
    }
    const nAuthors = readVarint(r);
    check(nAuthors >= shown, "doc: nAuthors");
    const venueName = readString(r);
    const doi = readString(r);
    const arxivId = readString(r);
    const oaUrl = readString(r);
    const pubDate = readString(r);
    check(DATE.test(pubDate), "doc: pubDate");
    const nRefsExternal = readVarint(r);
    check(r.pos === bytes.length, "doc: trailing bytes");
    return {
      openalexId,
      title,
      abstract,
      authors,
      nAuthors,
      venueName,
      doi,
      arxivId,
      oaUrl,
      pubDate,
      nRefsExternal,
    };
  });
}

/** Build `docs/b{blk}.bin` from up to 512 records, in doc-id order. */
export function writeDocBlock(docs: readonly DocRecord[]): Uint8Array {
  return writeBlockStore(Kind.doc, docs.map(encodeDoc));
}

export class DocBlockReader {
  private readonly store: BlockStoreReader;

  constructor(file: Uint8Array, opts: ReadOptions = {}) {
    this.store = new BlockStoreReader(file, Kind.doc, opts);
  }

  get count(): number {
    return this.store.count;
  }

  doc(i: number): DocRecord {
    return decodeDoc(this.store.record(i));
  }
}
