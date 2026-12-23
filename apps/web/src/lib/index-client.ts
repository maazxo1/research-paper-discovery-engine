/**
 * The browser's view of the static index (ADR-025): it reads `/idx/...` files itself, free
 * and HTTP-cached, with the same `@rpde/index-access` code the Worker uses.
 */
import {
  type AssetSource,
  fetchSource,
  type IndexHandle,
  openIndex,
  PaperReader,
  type PaperView,
} from "@rpde/index-access";
import { queryOptions } from "@tanstack/react-query";

export interface IndexClient {
  readonly handle: IndexHandle;
  readonly papers: PaperReader;
}

export function createIndexClient(source: AssetSource): () => Promise<IndexClient> {
  let client: Promise<IndexClient> | null = null;
  return () => {
    client ??= openIndex(source)
      .then((handle) => ({ handle, papers: new PaperReader(handle, source, 32) }))
      .catch((e: unknown) => {
        client = null;
        throw e;
      });
    return client;
  };
}

export const defaultIndexClient = createIndexClient(
  fetchSource({ fetch: (url) => fetch(url) }, globalThis.location?.origin ?? "http://localhost"),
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
