/**
 * A visitor's library: saved papers, notes and collections (ADR-057). Pure operations: each
 * returns the records that change, and the store writes them. Removed records stay as markers
 * without content, so that a later sync can tell "removed" from "never seen".
 */
import type { DocRecord } from "@rpde/index-format";

export const MAX_PAPERS = 1000;
export const MAX_COLLECTIONS = 50;
export const MAX_NOTE = 2000;
export const MAX_NAME = 100;
/** How long the marker of a removed record is kept. */
export const MARKER_MS = 90 * 24 * 3600_000;

/** What the library shows and exports without reading the index. */
export interface PaperInfo {
  readonly title: string;
  /** At most the first 10; `nAuthors` is the full count. */
  readonly authors: readonly string[];
  readonly nAuthors: number;
  readonly venue: string;
  readonly year: number | null;
  readonly openAccess: boolean;
  readonly retracted: boolean;
  /** Null until the paper's record was read (a result row has less than an export needs). */
  readonly ids: {
    readonly doi: string | null;
    readonly arxiv: string | null;
    readonly pubDate: string | null;
  } | null;
}

export interface SavedPaper {
  readonly key: string;
  readonly info: PaperInfo;
  readonly note: string;
  readonly collections: readonly string[];
  readonly savedAt: number;
  readonly updatedAt: number;
  readonly deletedAt: number | null;
}

export interface Collection {
  readonly id: string;
  readonly name: string;
  readonly createdAt: number;
  readonly updatedAt: number;
  readonly deletedAt: number | null;
}

export interface Library {
  readonly papers: ReadonlyMap<string, SavedPaper>;
  readonly collections: ReadonlyMap<string, Collection>;
}

/** Records to write; each replaces the record with the same key or id. */
export interface Change {
  readonly papers?: readonly SavedPaper[];
  readonly collections?: readonly Collection[];
}

export const EMPTY: Library = { papers: new Map(), collections: new Map() };

/** A change the library refuses, with the sentence to show. */
export class LibraryError extends Error {
  override readonly name = "LibraryError";
}

/** Later than the record it replaces, also when the device's clock was set back. */
const after = (now: number, previous: number | undefined) =>
  previous === undefined ? now : Math.max(now, previous + 1);

export function applyChange(lib: Library, c: Change): Library {
  const papers = new Map(lib.papers);
  for (const p of c.papers ?? []) papers.set(p.key, p);
  const collections = new Map(lib.collections);
  for (const x of c.collections ?? []) collections.set(x.id, x);
  return { papers, collections };
}

export function isSaved(lib: Library, key: string): boolean {
  return lib.papers.get(key)?.deletedAt === null;
}

/** Saved papers, newest first; with `collection`, only those in it. */
export function savedPapers(lib: Library, collection?: string): SavedPaper[] {
  return [...lib.papers.values()]
    .filter((p) => p.deletedAt === null)
    .filter((p) => collection === undefined || p.collections.includes(collection))
    .sort((a, b) => b.savedAt - a.savedAt || (a.key < b.key ? -1 : 1));
}

export function collectionsByName(lib: Library): Collection[] {
  return [...lib.collections.values()]
    .filter((c) => c.deletedAt === null)
    .sort((a, b) => a.name.localeCompare(b.name) || (a.id < b.id ? -1 : 1));
}

export function savePaper(lib: Library, key: string, info: PaperInfo, now: number): Change {
  if (isSaved(lib, key)) return {};
  if (savedPapers(lib).length >= MAX_PAPERS) {
    throw new LibraryError(`The library is full: it holds ${MAX_PAPERS} papers.`);
  }
  const updatedAt = after(now, lib.papers.get(key)?.updatedAt);
  return {
    papers: [{ key, info, note: "", collections: [], savedAt: now, updatedAt, deletedAt: null }],
  };
}

const NO_INFO: PaperInfo = {
  title: "",
  authors: [],
  nAuthors: 0,
  venue: "",
  year: null,
  openAccess: false,
  retracted: false,
  ids: null,
};

export function removePaper(lib: Library, key: string, now: number): Change {
  const p = lib.papers.get(key);
  if (p === undefined || p.deletedAt !== null) return {};
  const at = after(now, p.updatedAt);
  return {
    papers: [{ ...p, info: NO_INFO, note: "", collections: [], updatedAt: at, deletedAt: at }],
  };
}

/** Undoes a removal: the paper as it was, as a newer change than the removal. */
export function restorePaper(lib: Library, was: SavedPaper, now: number): Change {
  if (isSaved(lib, was.key)) return {};
  const updatedAt = after(now, lib.papers.get(was.key)?.updatedAt);
  const collections = was.collections.filter((id) => lib.collections.get(id)?.deletedAt === null);
  return { papers: [{ ...was, collections, updatedAt }] };
}

function edit(lib: Library, key: string, now: number, part: Partial<SavedPaper>): Change {
  const p = lib.papers.get(key);
  if (p === undefined || p.deletedAt !== null) return {};
  return { papers: [{ ...p, ...part, updatedAt: after(now, p.updatedAt) }] };
}

export function setNote(lib: Library, key: string, note: string, now: number): Change {
  const text = note.trim().slice(0, MAX_NOTE);
  return lib.papers.get(key)?.note === text ? {} : edit(lib, key, now, { note: text });
}

export function setInCollection(
  lib: Library,
  key: string,
  id: string,
  on: boolean,
  now: number,
): Change {
  const have = lib.papers.get(key)?.collections ?? [];
  if (have.includes(id) === on || lib.collections.get(id)?.deletedAt !== null) return {};
  return edit(lib, key, now, { collections: on ? [...have, id] : have.filter((x) => x !== id) });
}

/** Adds what an export needs to a paper saved from a result row. */
export function completeInfo(lib: Library, key: string, rec: DocRecord, now: number): Change {
  const p = lib.papers.get(key);
  if (p === undefined || p.deletedAt !== null || p.info.ids !== null) return {};
  return edit(lib, key, now, {
    info: {
      ...p.info,
      authors: rec.authors.map((a) => a.name),
      nAuthors: rec.nAuthors,
      venue: rec.venueName || p.info.venue,
      ids: { doi: rec.doi || null, arxiv: rec.arxivId || null, pubDate: rec.pubDate || null },
    },
  });
}

function validName(lib: Library, name: string, except?: string): string {
  const text = name.trim().replace(/\s+/g, " ").slice(0, MAX_NAME);
  if (text === "") throw new LibraryError("A collection needs a name.");
  const same = (a: string) => a.toLowerCase() === text.toLowerCase();
  if (collectionsByName(lib).some((c) => c.id !== except && same(c.name))) {
    throw new LibraryError(`There is already a collection named “${text}”.`);
  }
  return text;
}

export function addCollection(lib: Library, id: string, name: string, now: number): Change {
  const valid = validName(lib, name);
  if (collectionsByName(lib).length >= MAX_COLLECTIONS) {
    throw new LibraryError(`A library holds up to ${MAX_COLLECTIONS} collections.`);
  }
  return {
    collections: [{ id, name: valid, createdAt: now, updatedAt: now, deletedAt: null }],
  };
}

export function renameCollection(lib: Library, id: string, name: string, now: number): Change {
  const c = lib.collections.get(id);
  if (c === undefined || c.deletedAt !== null) return {};
  const valid = validName(lib, name, id);
  if (valid === c.name) return {};
  return { collections: [{ ...c, name: valid, updatedAt: after(now, c.updatedAt) }] };
}

/** Removes a collection; its papers stay in the library. */
export function removeCollection(lib: Library, id: string, now: number): Change {
  const c = lib.collections.get(id);
  if (c === undefined || c.deletedAt !== null) return {};
  const at = after(now, c.updatedAt);
  return {
    collections: [{ ...c, name: "", updatedAt: at, deletedAt: at }],
    papers: savedPapers(lib, id).map((p) => ({
      ...p,
      collections: p.collections.filter((x) => x !== id),
      updatedAt: after(now, p.updatedAt),
    })),
  };
}

/** Markers old enough to forget. */
export function expiredMarkers(
  lib: Library,
  now: number,
): { papers: string[]; collections: string[] } {
  const old = (r: { readonly deletedAt: number | null }) =>
    r.deletedAt !== null && now - r.deletedAt > MARKER_MS;
  return {
    papers: [...lib.papers.values()].filter(old).map((p) => p.key),
    collections: [...lib.collections.values()].filter(old).map((c) => c.id),
  };
}
