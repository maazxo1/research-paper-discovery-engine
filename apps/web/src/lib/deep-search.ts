/**
 * One Deep Search run (doc 16 §3, ADR-043), in the browser: search the question and a few
 * sub-searches, fuse, follow citations, let the Worker's model grade the best candidates, and
 * search once more when few of them are good. No UI here; `onUpdate` gets every state.
 *
 * Only the first step can fail the run: a refused plan (limits, budget). After that every
 * failure costs one ingredient (a sub-search, a batch of grades, the reasons), is noted for
 * the reader, and the best list so far stands.
 */
import { rrf } from "@rpde/ranking";
import { expandByCitations, MAX_SEEDS } from "@rpde/search";
import { BATCH, type DeepApi } from "./deep-api.js";
import type { IndexClient } from "./index-client.js";
import type { SearchApi, SearchResponse } from "./search-api.js";
import { type Hit, toResult } from "./search-query.js";

/** Results asked of each search (the API's largest page). */
const PER_SEARCH = 50;
/** Papers graded per round. */
export const CANDIDATES = 60;
/** Grading calls in flight at once. */
const PARALLEL_GRADES = 3;
/** Abstract blocks read per round (~370 KB each); other papers are graded on their snippet. */
export const MAX_ABSTRACT_BLOCKS = 12;
/** A grade from here up counts as good. */
export const GOOD = 2;
/** Below this a graded paper is left out of the list. */
export const RELATED = 0.5;
/** Rows shown. The evaluation scores this same list (ADR-058). */
export const SHOWN = 50;

/** What the evaluation chooses between (ADR-058); the page always runs with DEEP_SETTINGS. */
export interface DeepSettings {
  /** Sub-searches used in round one, at most (the model writes up to four). */
  readonly subSearches: number;
  readonly citations: boolean;
  /** A second round runs when fewer papers than this are good; 0 means one round. */
  readonly enoughGood: number;
}
export const DEEP_SETTINGS: DeepSettings = { subSearches: 4, citations: true, enoughGood: 10 };

export type DeepStep = "plan" | "search" | "citations" | "grade" | "explain" | "done";

export interface DeepRow {
  readonly hit: Hit;
  /** 0 to 3; null when the paper was not graded. */
  readonly score: number | null;
  readonly reason: string | null;
}

export interface DeepState {
  readonly question: string;
  readonly step: DeepStep;
  readonly round: 1 | 2;
  /** The sub-searches written for the question. */
  readonly queries: readonly string[];
  /** Different papers found so far. */
  readonly found: number;
  readonly graded: number;
  readonly toGrade: number;
  readonly rows: readonly DeepRow[];
  readonly terms: ReadonlySet<string>;
  /** Papers judged unrelated and left out. */
  readonly dropped: number;
  readonly notes: readonly string[];
}

export interface DeepDeps {
  readonly api: DeepApi;
  readonly search: SearchApi;
  readonly getClient: () => Promise<IndexClient>;
}

const NOTES = {
  plan: "No other wordings could be written, so only your own question was searched.",
  search: "Some of the searches failed, so a few papers may be missing.",
  citations: "Citations could not be followed.",
  grade: "Some papers could not be read closely. They are in search order, without a match label.",
  second: "The second round of searches could not run.",
  explain: "Reasons could not be written this time.",
} as const;

type Result = SearchResponse["results"][number];

/** An ungraded paper sorts below the related ones and above the unrelated. */
const UNGRADED = 0.99;

export async function runDeepSearch(
  question: string,
  deps: DeepDeps,
  signal: AbortSignal,
  onUpdate: (s: DeepState) => void,
  settings: DeepSettings = DEEP_SETTINGS,
): Promise<DeepState> {
  const lists: { name: string; ids: number[]; weight: number }[] = [];
  /** Papers by doc id; new papers bring their card along. */
  const results = new Map<number, Result>();
  const hits = new Map<number, Hit>();
  const scores = new Map<number, number>();
  const texts = new Map<number, string>();
  const reasons = new Map<number, string>();
  const terms = new Set<string>();
  const notes = new Set<string>();
  let queries: readonly string[] = [];
  let step: DeepStep = "plan";
  let round: 1 | 2 = 1;
  let toGrade = 0;

  const fused = (): number[] => rrf(lists, 60, Number.POSITIVE_INFINITY).map((c) => c.id);
  const value = (doc: number): number => scores.get(doc) ?? UNGRADED;
  /** The papers whose cards are read, best first: by grade, ties in fused order. */
  const ordered = (): number[] =>
    fused()
      .filter((d) => hits.get(d)?.paper != null)
      .map((d, i) => ({ d, i, v: value(d) }))
      .sort((a, b) => b.v - a.v || a.i - b.i)
      .map((x) => x.d);

  const state = (): DeepState => {
    const all = ordered();
    const kept = all.filter((d) => value(d) >= RELATED);
    return {
      question,
      step,
      round,
      queries,
      found: results.size,
      graded: scores.size,
      toGrade,
      rows: kept.slice(0, SHOWN).map((d, i) => ({
        hit: { ...(hits.get(d) as Hit), rank: i + 1 },
        score: scores.get(d) ?? null,
        reason: reasons.get(d) ?? null,
      })),
      terms,
      dropped: all.length - kept.length,
      notes: [...notes],
    };
  };
  const update = (next?: DeepStep) => {
    if (next !== undefined) step = next;
    if (!signal.aborted) onUpdate(state());
  };
  /** Runs one optional ingredient: its failure becomes a note, an abort ends the run. */
  const attempt = async <T>(note: keyof typeof NOTES, f: () => Promise<T>): Promise<T | null> => {
    try {
      return await f();
    } catch (e) {
      signal.throwIfAborted();
      console.warn(`deep search: ${note} failed`, e);
      notes.add(NOTES[note]);
      return null;
    }
  };

  const search = async (q: string) => {
    const params = new URLSearchParams({ q, mode: "standard", size: String(PER_SEARCH) });
    const [r, client] = await Promise.all([
      deps.search(params.toString(), signal),
      deps.getClient(),
    ]);
    // A deploy in mid-run changes what doc ids mean: such a list cannot be mixed in.
    if (r.index_version !== client.handle.v) throw new Error("another index version");
    for (const x of r.results) if (!results.has(x.doc)) results.set(x.doc, x);
    if (lists.length === 0) for (const t of r.query.terms) terms.add(t);
    lists.push({ name: q, ids: r.results.map((x) => x.doc), weight: 1 });
  };

  /** Reads the cards of `docs` that are not here yet. */
  const readCards = async (docs: readonly number[]) => {
    const client = await deps.getClient();
    const missing = docs.filter((d) => !hits.has(d)).flatMap((d) => results.get(d) ?? []);
    if (missing.length === 0) return;
    const response: SearchResponse = {
      index_version: client.handle.v,
      query: { raw: question, class: "", terms: [], warnings: [] },
      degraded: [],
      partial: false,
      pool: missing.length,
      page: 1,
      size: missing.length,
      results: missing,
      facets: { year: [], field: [] },
    };
    for (const h of (await toResult(response, client)).hits) hits.set(h.doc, h);
  };

  const followCitations = async () => {
    const client = await deps.getClient();
    const seeds = fused().filter((d) => results.get(d)?.is_new === false);
    const more = await expandByCitations(seeds.slice(0, MAX_SEEDS), client.papers);
    for (const { doc } of more) {
      if (!results.has(doc)) results.set(doc, { doc, is_new: false, card: null });
    }
    lists.push({ name: `citations ${round}`, ids: more.map((m) => m.doc), weight: 1 });
  };

  const gradeCandidates = async (token: string) => {
    const docs = fused()
      .filter((d) => !scores.has(d))
      .slice(0, CANDIDATES);
    await readCards(docs);
    const readable = docs.filter((d) => hits.get(d)?.paper != null);
    toGrade += readable.length;
    update("grade");
    const client = await deps.getClient();
    const base = readable.filter((d) => results.get(d)?.is_new === false);
    const abstracts = await client.papers.abstractsOf(base, MAX_ABSTRACT_BLOCKS);
    for (const d of readable) texts.set(d, abstracts.get(d) || (hits.get(d) as Hit).snippet);

    const batches = Array.from({ length: Math.ceil(readable.length / BATCH) }, (_, i) =>
      readable.slice(i * BATCH, (i + 1) * BATCH),
    );
    const worker = async () => {
      for (let b = batches.shift(); b !== undefined; b = batches.shift()) {
        const batch = b;
        await attempt("grade", async () => {
          const got = await deps.api.grade(token, batch.map(textOf), signal);
          if (got === null) throw new Error("no grades");
          batch.forEach((d, i) => {
            scores.set(d, got[i] as number);
          });
        });
        update();
      }
    };
    await Promise.all(Array.from({ length: PARALLEL_GRADES }, worker));
  };
  const textOf = (d: number) => ({
    title: hits.get(d)?.paper?.title ?? "",
    abstract: texts.get(d) ?? "",
  });

  // Round 1. The question itself is always searched, and does not wait for the plan.
  update("plan");
  const asked = attempt("search", () => search(question));
  asked.catch(ignore); // awaited below, unless the plan is refused first
  const plan = await deps.api.plan(question, signal);
  queries = plan.queries.slice(0, settings.subSearches);
  if (plan.queries.length === 0) notes.add(NOTES.plan);
  update("search");
  void asked
    .then(async () => {
      await readCards(fused().slice(0, SHOWN));
      if (step === "search") update();
    }, ignore)
    .catch(ignore);
  await Promise.all([asked, ...queries.map((q) => attempt("search", () => search(q)))]);
  if (results.size > 0) {
    if (settings.citations) {
      update("citations");
      await attempt("citations", followCitations);
    }
    await attempt("grade", () => gradeCandidates(plan.token));
  }

  // Round 2: only when grading worked and found few good papers.
  const good = () => [...scores.values()].filter((s) => s >= GOOD).length;
  if (scores.size > 0 && good() < settings.enoughGood) {
    await attempt("second", async () => {
      const best = ordered()
        .slice(0, BATCH)
        .map((d) => textOf(d).title);
      const more = (await deps.api.planMore(plan.token, best, signal)).filter(
        (q) => !queries.includes(q),
      );
      if (more.length === 0) return;
      round = 2;
      queries = [...queries, ...more];
      update("search");
      await Promise.all(more.map((q) => attempt("search", () => search(q))));
      await gradeCandidates(plan.token);
    });
  }

  const top = ordered()
    .filter((d) => value(d) >= RELATED)
    .slice(0, BATCH);
  if (scores.size > 0 && top.length > 0) {
    update("explain");
    await attempt("explain", async () => {
      const got = await deps.api.explain(plan.token, top.map(textOf), signal);
      if (got.every((r) => r === null)) throw new Error("no reasons");
      top.forEach((d, i) => {
        const r = got[i];
        if (typeof r === "string") reasons.set(d, r);
      });
    });
  }
  signal.throwIfAborted();
  update("done");
  return state();
}

const ignore = () => {};

/** A grade in words, as the results page shows it. */
export function gradeLabel(score: number | null): string | undefined {
  if (score === null) return undefined;
  if (score >= 2.5) return "Strong match";
  if (score >= 1.5) return "Good match";
  return "Related";
}

/** What the run is doing, for the page and for screen readers. */
export function progressText(s: DeepState): string {
  const again = s.round === 2 ? " again" : "";
  switch (s.step) {
    case "plan":
      return "Working out other ways to ask this…";
    case "search":
      return `Searching${again} with ${s.queries.length + 1} wordings…`;
    case "citations":
      return `Following citations from the best of ${s.found} papers…`;
    case "grade":
      return `Reading abstracts${again}: ${s.graded} of ${s.toGrade}…`;
    case "explain":
      return "Writing why the top papers match…";
    case "done":
      return `Done. ${s.found} papers found, ${s.graded} read closely.`;
  }
}
