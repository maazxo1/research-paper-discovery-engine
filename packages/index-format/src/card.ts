import { ByteReader, ByteWriter, readVarint, writeVarint } from "@rpde/codecs";
import { BlockStoreReader, writeBlockStore } from "./blockstore.js";
import { Kind } from "./constants.js";
import { check, guard } from "./errors.js";
import type { ReadOptions } from "./header.js";
import { readString, writeString } from "./text.js";

/** Card flags (doc 04 §5.1). */
export const CardFlag = { openAccess: 1, retracted: 2, preprint: 4 } as const;

/** Everything a result card shows, and the text the reranker scores (§5.1). */
export interface Card {
  /**
   * Stable public key of the paper (`oa:W…`, `arxiv:…`, `doi:…` or `s2:…`, see `paperKey`),
   * so result lists can link to the paper page without reading its doc record.
   */
  readonly key: string;
  readonly title: string;
  /** Total number of authors; `authors` holds at most the first 3 names. */
  readonly nAuthors: number;
  readonly authors: readonly string[];
  readonly venueShort: string;
  /** 0 = unknown. */
  readonly year: number;
  readonly cites: number;
  readonly flags: number;
  readonly snippet: string;
}

export const CARD_MAX_AUTHORS = 3;
const MAX_KEY_LENGTH = 256;

export function encodeCard(c: Card): Uint8Array {
  if (c.authors.length > CARD_MAX_AUTHORS || c.authors.length > c.nAuthors) {
    throw new RangeError("card: at most 3 author names, and no more than nAuthors");
  }
  if (!Number.isInteger(c.year) || c.year < 0 || c.year > 0xffff)
    throw new RangeError("card: year");
  if (!Number.isInteger(c.flags) || c.flags < 0 || c.flags > 0xff)
    throw new RangeError("card: flags");
  if (c.key.length > MAX_KEY_LENGTH) throw new RangeError("card: key too long");
  const w = new ByteWriter(256);
  writeString(w, c.key);
  writeString(w, c.title);
  writeVarint(w, c.nAuthors);
  writeVarint(w, c.authors.length);
  for (const a of c.authors) writeString(w, a);
  writeString(w, c.venueShort);
  w.u16(c.year);
  writeVarint(w, c.cites);
  w.u8(c.flags);
  writeString(w, c.snippet);
  return w.finish().slice();
}

export function decodeCard(bytes: Uint8Array): Card {
  return guard("card", () => {
    const r = new ByteReader(bytes);
    const key = readString(r);
    check(key.length <= MAX_KEY_LENGTH, "card: key length");
    const title = readString(r);
    const nAuthors = readVarint(r);
    const shown = readVarint(r);
    check(shown <= CARD_MAX_AUTHORS && shown <= nAuthors, "card: author count");
    const authors: string[] = [];
    for (let i = 0; i < shown; i++) authors.push(readString(r));
    const venueShort = readString(r);
    const year = r.u16();
    const cites = readVarint(r);
    const flags = r.u8();
    const snippet = readString(r);
    check(r.pos === bytes.length, "card: trailing bytes");
    return { key, title, nAuthors, authors, venueShort, year, cites, flags, snippet };
  });
}

/** Build `card/c{blk}.bin` from up to 512 cards, in doc-id order. */
export function writeCardBlock(cards: readonly Card[]): Uint8Array {
  return writeBlockStore(Kind.card, cards.map(encodeCard));
}

export class CardBlockReader {
  private readonly store: BlockStoreReader;

  constructor(file: Uint8Array, opts: ReadOptions = {}) {
    this.store = new BlockStoreReader(file, Kind.card, opts);
  }

  get count(): number {
    return this.store.count;
  }

  /** Card of the doc at position `i` in the block (`doc_id & 511`). */
  card(i: number): Card {
    return decodeCard(this.store.record(i));
  }
}
