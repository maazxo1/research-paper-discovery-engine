/**
 * The Worker's Deep Search calls (doc 07 §2.4, doc 16). A refused request (limits, budget,
 * switched off) throws `DeepRefusal`; a model that failed comes back as an empty answer, so
 * the run carries on with what it has.
 */
import { clip, type Fetcher } from "./rerank.js";
import { problemOf } from "./search-api.js";

export const MIN_QUESTION = 10;
export const MAX_QUESTION = 500;
const MAX_TITLE = 300;
const MAX_ABSTRACT = 1500;
/** Papers per `grade` or `explain` call. */
export const BATCH = 10;

export interface DeepText {
  readonly title: string;
  readonly abstract: string;
}

export interface DeepApi {
  plan(question: string, signal: AbortSignal): Promise<{ token: string; queries: string[] }>;
  planMore(token: string, titles: readonly string[], signal: AbortSignal): Promise<string[]>;
  grade(
    token: string,
    papers: readonly DeepText[],
    signal: AbortSignal,
  ): Promise<readonly number[] | null>;
  explain(
    token: string,
    papers: readonly DeepText[],
    signal: AbortSignal,
  ): Promise<readonly (string | null)[]>;
}

export class DeepRefusal extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "DeepRefusal";
  }
}

const refusalText = (status: number, title: string): string => {
  if (status === 404) return "Deep Search is not available right now.";
  if (status === 429)
    return title.includes("budget")
      ? "Today's free Deep Search allowance is used up. It starts again at 00:00 UTC."
      : "You have used today's three deep searches. They start again at 00:00 UTC.";
  if (status === 409) return "This Deep Search ran out of time.";
  return "Deep Search could not start. Try again in a moment.";
};

/** Longer than the Worker's own model timeouts (8 s), for the network round trip. */
const TIMEOUT_MS = 12_000;

export function httpDeepApi(doFetch: Fetcher = (i, init) => fetch(i, init)): DeepApi {
  const post = async <T>(step: string, body: unknown, signal: AbortSignal): Promise<T> => {
    const res = await doFetch(`/v1/deep/${step}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.any([signal, AbortSignal.timeout(TIMEOUT_MS)]),
    });
    if (res.ok) return (await res.json()) as T;
    const p = await problemOf(res);
    throw new DeepRefusal(p.status, refusalText(p.status, p.title));
  };
  const wire = (papers: readonly DeepText[]) =>
    papers.map((p) => ({
      title: clip(p.title, MAX_TITLE),
      abstract: clip(p.abstract, MAX_ABSTRACT),
    }));
  return {
    async plan(question, signal) {
      const r = await post<{ run_token: string; queries: string[] }>("plan", { question }, signal);
      return { token: r.run_token, queries: r.queries };
    },
    async planMore(run_token, titles, signal) {
      const body = { run_token, titles: titles.slice(0, BATCH).map((t) => clip(t, MAX_TITLE)) };
      return (await post<{ queries: string[] }>("plan", body, signal)).queries;
    },
    async grade(run_token, papers, signal) {
      const body = { run_token, papers: wire(papers) };
      const { scores } = await post<{ scores: number[] | null }>("grade", body, signal);
      return scores?.length === papers.length ? scores : null;
    },
    async explain(run_token, papers, signal) {
      const body = { run_token, papers: wire(papers) };
      return (await post<{ reasons: (string | null)[] }>("explain", body, signal)).reasons;
    },
  };
}
