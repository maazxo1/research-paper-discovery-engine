/** The library in React: one store per page, swapped by tests. */
import type { PaperSummary, PaperView } from "@rpde/index-access";
import { createContext, useContext, useSyncExternalStore } from "react";
import type { IndexClient } from "../index-client.js";
import { completeInfo, type PaperInfo, savePaper } from "./library.js";
import {
  broadcastAnnouncer,
  indexedDbBackend,
  type LibrarySnapshot,
  LibraryStore,
} from "./store.js";

export const LibraryContext = createContext(
  new LibraryStore(indexedDbBackend(), broadcastAnnouncer()),
);

export const useLibraryStore = (): LibraryStore => useContext(LibraryContext);

/** Part of the library. Renders again only when `select` gives a different value. */
export function useLibrary<T>(select: (s: LibrarySnapshot) => T): T {
  const store = useLibraryStore();
  return useSyncExternalStore(store.subscribe, () => select(store.getSnapshot()));
}

/** What a result row knows about a paper. */
export function infoOfSummary(p: Omit<PaperSummary, "key">): PaperInfo {
  return {
    title: p.title,
    authors: p.authors,
    nAuthors: p.nAuthors,
    venue: p.venue,
    year: p.year,
    openAccess: p.openAccess,
    retracted: p.retracted,
    ids: null,
  };
}

/** What the paper page knows: everything an export needs. */
export function infoOfView(p: PaperView): PaperInfo {
  return {
    ...infoOfSummary(p),
    authors: p.authorList,
    venue: p.venueName || p.venue,
    ids: { doi: p.ids.doi, arxiv: p.ids.arxiv, pubDate: p.pubDate },
  };
}

/** Reads what an export needs of a paper saved from a result row, and stores it. */
export async function completePaper(
  store: LibraryStore,
  getClient: () => Promise<IndexClient>,
  key: string,
): Promise<void> {
  const rec = await (await getClient()).papers.record(key);
  if (rec !== null) await store.update((lib, now) => completeInfo(lib, key, rec, now));
}

export async function save(
  store: LibraryStore,
  getClient: () => Promise<IndexClient>,
  key: string,
  info: PaperInfo,
): Promise<void> {
  await store.update((lib, now) => savePaper(lib, key, info, now));
  // Asks the browser not to clear this storage when it runs out of space.
  void globalThis.navigator?.storage?.persist?.().catch(() => {});
  // A failure is made up for by the export, which reads what is still missing.
  if (info.ids === null) await completePaper(store, getClient, key).catch(() => {});
}
