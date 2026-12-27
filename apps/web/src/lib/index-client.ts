/**
 * The browser's view of the static index (ADR-025): it reads `/idx/...` files itself, free
 * and HTTP-cached, with the same `@rpde/index-access` code the Worker uses.
 */
import {
  type AssetSource,
  BROWSER_HEDGE,
  type EgoGraph,
  fetchSource,
  hedgedFetcher,
  type IndexHandle,
  openIndex,
  PaperReader,
  type PaperView,
} from "@rpde/index-access";
import { type Centroids, paths, readCentroids } from "@rpde/index-format";
import { queryOptions } from "@tanstack/react-query";
import { type FullText, fullText } from "./full-text.js";

export interface IndexClient {
  readonly handle: IndexHandle;
  readonly papers: PaperReader;
  /** The static index files, through the browser's HTTP cache. */
  readonly source: AssetSource;
  /** The IVF centroids (vec/centroids.bin), loaded once on first use. */
  centroids(): Promise<Centroids>;
}

/** Opens a client over `source`. Each call of the result returns the same client. */
export type GetIndexClient = (() => Promise<IndexClient>) & {
  /** Forget the client, so the next call reads the manifest again (a new index deployed). */
  reset(): void;
};

export function createIndexClient(source: AssetSource): GetIndexClient {
  let client: Promise<IndexClient> | null = null;
  const get = () => {
    client ??= openIndex(source)
      .then((handle): IndexClient => {
        let cents: Promise<Centroids> | null = null;
        return {
          handle,
          papers: new PaperReader(handle, source, 32),
          source,
          centroids: () => {
            cents ??= source
              .get(paths.centroids(handle.v))
              .then((bytes) => {
                if (bytes === null) throw new Error("centroids are missing");
                return readCentroids(bytes);
              })
              .catch((e: unknown) => {
                cents = null;
                throw e;
              });
            return cents;
          },
        };
      })
      .catch((e: unknown) => {
        client = null;
        throw e;
      });
    return client;
  };
  return Object.assign(get, {
    reset: () => {
      client = null;
    },
  });
}

/**
 * The static index over HTTP, as the browser reads it: through the HTTP cache, with hedged
 * requests so one stalled file cannot hold a search for many seconds (BROWSER_HEDGE).
 */
export function browserIndexSource(origin: string): AssetSource {
  return fetchSource(
    hedgedFetcher((url, init) => fetch(url, { signal: init.signal as AbortSignal }), BROWSER_HEDGE),
    origin,
  );
}

export const defaultIndexClient = createIndexClient(
  browserIndexSource(globalThis.location?.origin ?? "http://localhost"),
);

export const NEIGHBOURS = 20;

export function indexQuery(getClient: () => Promise<IndexClient>) {
  return queryOptions({
    queryKey: ["index"],
    queryFn: async () => (await getClient()).handle,
    staleTime: Number.POSITIVE_INFINITY,
  });
}

export function paperQuery(getClient: () => Promise<IndexClient>, key: string) {
  return queryOptions({
    queryKey: ["paper", key],
    queryFn: async (): Promise<PaperView | null> =>
      (await getClient()).papers.paper(key, { neighbours: NEIGHBOURS }),
    staleTime: Number.POSITIVE_INFINITY,
  });
}

/** Where `key` can be read in full (`/read/{key}`): null when the paper is not in the index. */
export function fullTextQuery(getClient: () => Promise<IndexClient>, key: string) {
  return queryOptions({
    queryKey: ["full-text", key],
    queryFn: async (): Promise<{ title: string; link: FullText | null } | null> => {
      const rec = await (await getClient()).papers.record(key);
      if (rec === null) return null;
      const link = fullText({ oaUrl: rec.oaUrl, arxiv: rec.arxivId, doi: rec.doi });
      return { title: rec.title, link };
    },
    staleTime: Number.POSITIVE_INFINITY,
  });
}

/** The citation map's data (PaperReader.ego): immutable per index version. */
export function egoQuery(getClient: () => Promise<IndexClient>, key: string) {
  return queryOptions({
    queryKey: ["ego", key],
    queryFn: async (): Promise<EgoGraph | null> => (await getClient()).papers.ego(key),
    staleTime: Number.POSITIVE_INFINITY,
  });
}

/**
 * Warms what every search needs (manifest, centroids) once the page is idle, so the first
 * search only waits for its own pack and cluster files. Both are immutable per index
 * version and stay in the HTTP cache (ADR-031).
 */
export function prefetchSearchIndex(getClient: () => Promise<IndexClient>): void {
  const run = () => {
    void getClient()
      .then((c) => c.centroids())
      .catch(() => {}); // the first search retries and reports
  };
  if (typeof globalThis.requestIdleCallback === "function") {
    globalThis.requestIdleCallback(run, { timeout: 3000 });
  } else {
    setTimeout(run, 1000);
  }
}
