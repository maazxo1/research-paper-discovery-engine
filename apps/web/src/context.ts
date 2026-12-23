import { createContext, useContext } from "react";
import { browserSearchApi } from "./lib/browser-search.js";
import { defaultIndexClient, type IndexClient } from "./lib/index-client.js";
import { httpSearchApi, type SearchApi } from "./lib/search-api.js";

/** Lets tests swap the HTTP index source for an in-memory one. */
export const IndexClientContext = createContext<() => Promise<IndexClient>>(defaultIndexClient);

export function useIndexClient(): () => Promise<IndexClient> {
  return useContext(IndexClientContext);
}

/**
 * The search the page runs: retrieval in the browser, the Worker's `/v1/search` as fallback
 * (ADR-031). Tests swap in their own.
 */
export const defaultSearchApi: SearchApi = browserSearchApi({
  getClient: defaultIndexClient,
  fallback: httpSearchApi,
});

export const SearchApiContext = createContext<SearchApi>(defaultSearchApi);

export function useSearchApi(): SearchApi {
  return useContext(SearchApiContext);
}
