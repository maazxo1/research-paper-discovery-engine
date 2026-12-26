/**
 * Deep Search runs in progress, one per question, kept outside the page: opening a result and
 * coming back keeps the run and its list. State goes to the query cache; it ends with the tab.
 */
import type { QueryClient } from "@tanstack/react-query";
import { type DeepDeps, type DeepState, runDeepSearch } from "./deep-search.js";

export interface DeepRun {
  readonly status: "running" | "done" | "cancelled" | "failed";
  readonly state: DeepState | null;
  /** What to tell the reader (failed only). */
  readonly error: string | null;
}

export const deepKey = (question: string) => ["deep", question] as const;
const controllers = new Map<string, AbortController>();

export async function startDeep(
  queries: QueryClient,
  deps: DeepDeps,
  question: string,
): Promise<void> {
  if (controllers.has(question)) return;
  const controller = new AbortController();
  controllers.set(question, controller);
  const key = deepKey(question);
  queries.setQueryDefaults(key, { gcTime: Number.POSITIVE_INFINITY });
  let state: DeepState | null = null;
  const put = (status: DeepRun["status"], error: string | null = null) =>
    queries.setQueryData<DeepRun>(key, { status, state, error });
  put("running");
  try {
    await runDeepSearch(question, deps, controller.signal, (s) => {
      state = s;
      put("running");
    });
    put("done");
  } catch (e) {
    if (controller.signal.aborted) {
      put("cancelled");
      return;
    }
    const known = e instanceof Error && e.name === "DeepRefusal";
    if (!known) console.warn("deep search failed", e);
    put("failed", known ? e.message : "Deep Search could not start. Check your connection.");
    // The question's own search may still be running.
    controller.abort();
  } finally {
    controllers.delete(question);
  }
}

export function cancelDeep(question: string): void {
  controllers.get(question)?.abort();
}
