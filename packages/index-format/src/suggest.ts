import { ByteReader, ByteWriter } from "@rpde/codecs";
import { Kind } from "./constants.js";
import { check, guard } from "./errors.js";
import { openFile, type ReadOptions, writeFile } from "./header.js";
import { readString, writeString } from "./text.js";

/** Autocomplete partitions `suggest/{prefix}.bin` (kind 12, doc 04 §12). */
export const SuggestKind = { paper: 0, author: 1, topic: 2, venue: 3 } as const;
export type SuggestKind = (typeof SuggestKind)[keyof typeof SuggestKind];

export interface Suggestion {
  readonly label: string;
  readonly kind: SuggestKind;
  /** Doc id or entity id, depending on kind. */
  readonly ref: number;
  readonly weight: number;
}

export const SUGGEST_MAX_ENTRIES = 2000;

/**
 * Partition key of a label: its first two characters after folding (NFKD, combining marks
 * removed, lowercase), keeping only a–z and 0–9; anything else becomes `_`, and a label with
 * fewer than two such characters is padded with `_`. ASCII-only keys keep file names plain.
 * The builder and the browser both call this, so they always agree on the partition.
 */
export function suggestPrefix(label: string): string {
  const folded = label
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/\s+/g, "");
  let p = "";
  for (const ch of folded) {
    if (p.length === 2) break;
    p += /[a-z0-9]/.test(ch) ? ch : "_";
  }
  return p.padEnd(2, "_");
}

/** Entries are stored by descending weight (ties by label), so readers can stop early. */
export function writeSuggest(entries: readonly Suggestion[]): Uint8Array {
  if (entries.length > SUGGEST_MAX_ENTRIES) throw new RangeError("too many suggestions");
  const sorted = [...entries].sort(
    (a, b) => b.weight - a.weight || (a.label < b.label ? -1 : a.label > b.label ? 1 : 0),
  );
  const w = new ByteWriter();
  for (const e of sorted) {
    if (!Number.isInteger(e.weight) || e.weight < 0 || e.weight > 0xffff)
      throw new RangeError("weight");
    if (e.kind < 0 || e.kind > 3) throw new RangeError("kind");
    writeString(w, e.label);
    w.u8(e.kind);
    w.u32(e.ref);
    w.u16(e.weight);
  }
  return writeFile(Kind.suggest, sorted.length, w.finish(), { deflate: true });
}

export function readSuggest(file: Uint8Array, opts: ReadOptions = {}): Suggestion[] {
  const { header, payload } = openFile(file, Kind.suggest, opts);
  check(header.itemCount <= SUGGEST_MAX_ENTRIES, "too many suggestions");
  return guard("suggest", () => {
    const r = new ByteReader(payload);
    const out: Suggestion[] = [];
    let prev = Number.POSITIVE_INFINITY;
    for (let i = 0; i < header.itemCount; i++) {
      const label = readString(r);
      const kind = r.u8();
      check(kind <= 3, "suggest kind");
      const ref = r.u32();
      const weight = r.u16();
      check(weight <= prev, "suggest order");
      prev = weight;
      out.push({ label, kind: kind as SuggestKind, ref, weight });
    }
    check(r.pos === payload.length, "suggest trailing bytes");
    return out;
  });
}
