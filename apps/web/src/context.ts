import { createContext, useContext } from "react";
import { defaultIndexClient, type IndexClient } from "./lib/index-client.js";
import { httpSearchApi, type SearchApi } from "./lib/search-api.js";

/** Lets tests swap the HTTP index source for an in-memory one. */
export const IndexClientContext = createContext<() => Promise<IndexClient>>(defaultIndexClient);

export function useIndexClient(): () => Promise<IndexClient> {
  return useContext(IndexClientContext);
}

/** Lets tests answer `/v1/search` without a Worker. */
export const SearchApiContext = createContext<SearchApi>(httpSearchApi);

export function useSearchApi(): SearchApi {
  return useContext(SearchApiContext);
}
