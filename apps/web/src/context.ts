import { createContext, useContext } from "react";
import { defaultIndexClient, type IndexClient } from "./lib/index-client.js";

/** Lets tests swap the HTTP index source for an in-memory one. */
export const IndexClientContext = createContext<() => Promise<IndexClient>>(defaultIndexClient);

export function useIndexClient(): () => Promise<IndexClient> {
  return useContext(IndexClientContext);
}
