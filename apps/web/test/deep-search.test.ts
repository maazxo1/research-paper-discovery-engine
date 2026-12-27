import { type AssetSource, memorySource } from "@rpde/index-access";
import { buildIndex } from "@rpde/index-builder";
import { fixtureCorpus } from "@rpde/index-builder/fixture";
import { paths } from "@rpde/index-format";
import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import { cachedDeepApi, type Entry } from "../scripts/deep-cache.js";
import { type DeepApi, DeepRefusal, httpDeepApi } from "../src/lib/deep-api.js";
import { cancelDeep, type DeepRun, deepKey, startDeep } from "../src/lib/deep-runs.js";
import {
  CANDIDATES,
  DEEP_SETTINGS,
  type DeepDeps,
  type DeepState,
  gradeLabel,
  MAX_ABSTRACT_BLOCKS,
  progressText,
  runDeepSearch,
  SHOWN,
} from "../src/lib/deep-search.js";
import { createIndexClient } from "../src/lib/index-client.js";
import type { SearchApi, SearchResponse } from "../src/lib/search-api.js";

const corpus = fixtureCorpus();
const built = buildIndex(corpus, {
  indexVersion: 1,
  builtAt: "2026-12-23T00:00:00Z",
  gitSha: "test",
  snapshot: "fixture",
  skipAnnGate: true,
});
const reads: string[] = [];
const memory = memorySource([
  ...built.files,
  { path: paths.manifest, bytes: new TextEncoder().encode(JSON.stringify(built.manifest)) },
]);
const source: AssetSource = {
  get: (p) => {
    reads.push(p);
    return memory.get(p);
  },
};

const QUESTION = "which methods reduce hallucination?";
const range = (from: number, n: number) => Array.from({ length: n }, (_, i) => from + i);

const response = (docs: readonly number[], v = 1): SearchResponse => ({
  index_version: v,
  query: { raw: "", class: "nl", terms: ["method"], warnings: [] },
  degraded: [],
  partial: false,
  pool: docs.length,
  page: 1,
  size: 50,
  results: docs.map((doc) => ({ doc, is_new: false, card: null })),
  facets: { year: [], field: [] },
});

/** The question finds docs 0–49; sub-search "a" 40–89; "b" 100–119; round two's "c" 200–219. */
const LISTS: Record<string, number[]> = {
  [QUESTION]: range(0, 50),
  a: range(40, 50),
  b: range(100, 20),
  c: range(200, 20),
};
const searchApi: SearchApi = async (query) => {
  const docs = LISTS[new URLSearchParams(query).get("q") ?? ""];
  if (docs === undefined) throw new Error("search failed");
  return response(docs);
};

/** Grades by title: `score(doc)`. Records what it was asked. */
function fakes(over: Partial<DeepApi> = {}, score: (doc: number) => number = () => 2.6) {
  const docOf = new Map(corpus.docs.map((d, i) => [d.title, i]));
  const graded: string[][] = [];
  const api: DeepApi = {
    plan: async () => ({ token: "t", queries: ["a", "b"] }),
    planMore: async () => ["a", "c"],
    grade: async (_t, papers) => {
      graded.push(papers.map((p) => p.abstract));
      return papers.map((p) => score(docOf.get(p.title) ?? -1));
    },
    explain: async (_t, papers) => papers.map((p) => `Because ${p.title.slice(0, 5)}`),
    ...over,
  };
  const deps: DeepDeps = { api, search: searchApi, getClient: createIndexClient(source) };
  return { deps, graded };
}

async function run(deps: DeepDeps, signal = new AbortController().signal) {
  const states: DeepState[] = [];
  const final = await runDeepSearch(QUESTION, deps, signal, (s) => states.push(s));
  return { final, states };
}

describe("a Deep Search run", () => {
  it("searches several wordings, follows citations, grades and explains", async () => {
    reads.length = 0;
    const { deps, graded } = fakes();
    const { final, states } = await run(deps);
    expect(final).toMatchObject({ step: "done", round: 1, queries: ["a", "b"], notes: [] });
    // 110 papers from the three searches, and more through citations.
    expect(final.found).toBeGreaterThan(110);
    expect(final.graded).toBe(CANDIDATES);
    expect(final.toGrade).toBe(CANDIDATES);
    expect(graded).toHaveLength(6);
    expect(final.rows).toHaveLength(SHOWN);
    expect(final.rows.map((r) => r.hit.rank)).toEqual(range(1, SHOWN));
    expect(final.rows.slice(0, 10).every((r) => r.reason?.startsWith("Because"))).toBe(true);
    expect(final.rows[10]?.reason).toBeNull();
    // A list is on screen before the first grade arrives.
    expect(states.find((s) => s.rows.length > 0)?.graded).toBe(0);
    expect([...new Set(states.map((s) => s.step))]).toEqual([
      "plan",
      "search",
      "citations",
      "grade",
      "explain",
      "done",
    ]);
    const docReads = new Set(reads.filter((p) => p.includes("/docs/")));
    expect(docReads.size).toBeLessThanOrEqual(MAX_ABSTRACT_BLOCKS);
    // The grader read whole abstracts, not the cards' snippets.
    expect(graded.flat()).toContain(corpus.docs[0]?.abstract);
  });

  it("puts better grades first and leaves unrelated papers out", async () => {
    const { deps } = fakes({}, (d) => (d === 45 ? 3 : d % 2 === 0 ? 0 : 2));
    const { final } = await run(deps);
    expect(final.rows[0]?.hit.doc).toBe(45);
    expect(final.rows.every((r) => r.score !== null && r.score >= 2)).toBe(true);
    expect(final.dropped).toBeGreaterThan(0);
  });

  it("searches once more when few papers are good, and grades only new ones", async () => {
    const { deps, graded } = fakes({}, (d) => (d >= 200 ? 3 : 1));
    const { final } = await run(deps);
    expect(final).toMatchObject({ step: "done", round: 2, queries: ["a", "b", "c"] });
    expect(final.graded).toBeGreaterThan(CANDIDATES);
    expect(final.graded).toBeLessThanOrEqual(2 * CANDIDATES);
    expect(graded.length).toBeLessThanOrEqual(12);
    expect(final.rows[0]?.hit.doc).toBeGreaterThanOrEqual(200);
  });
});

describe("when something fails", () => {
  const broken = async () => {
    throw new Error("down");
  };

  it("leaves out the parts a setting switches off", async () => {
    const seen: string[] = [];
    const search: SearchApi = (q) => {
      seen.push(new URLSearchParams(q).get("q") ?? "");
      return searchApi(q);
    };
    const go = async (over: Partial<typeof DEEP_SETTINGS>) => {
      seen.length = 0;
      const steps = new Set<string>();
      const { deps } = fakes({}, () => 0.8);
      const signal = new AbortController().signal;
      const r = await runDeepSearch(
        QUESTION,
        { ...deps, search },
        signal,
        (s) => steps.add(s.step),
        { ...DEEP_SETTINGS, ...over },
      );
      return { r, steps, seen: [...seen] };
    };
    const one = await go({ subSearches: 1, enoughGood: 0 });
    expect(one.seen.sort()).toEqual([QUESTION, "a"].sort());
    expect(one.r.round).toBe(1);
    const none = await go({ subSearches: 0, citations: false, enoughGood: 0 });
    expect(none.seen).toEqual([QUESTION]);
    expect(none.steps.has("citations")).toBe(false);
    expect(none.r.notes).toEqual([]);
    expect((await go({})).r.round).toBe(2);
  });

  it("keeps the fused list when grading is unavailable", async () => {
    const explain = vi.fn(broken);
    const { final } = await run(fakes({ grade: async () => null, explain }).deps);
    expect(final.step).toBe("done");
    expect(final.rows).toHaveLength(SHOWN);
    expect(final.rows.every((r) => r.score === null)).toBe(true);
    expect(final.notes.join()).toContain("could not be read closely");
    expect(explain).not.toHaveBeenCalled(); // nothing says which papers deserve a reason
  });

  it("carries on without sub-searches, reasons, or a second round", async () => {
    const plan = async () => ({ token: "t", queries: [] as string[] });
    const { final } = await run(
      fakes({ plan, explain: broken, planMore: broken }, (d) => (d < 5 ? 3 : 1)).deps,
    );
    expect(final).toMatchObject({ step: "done", round: 1 });
    expect(final.notes).toHaveLength(3);
    expect(final.rows[0]?.score).toBe(3);
  });

  it("places ungraded papers below related ones", async () => {
    let n = 0;
    const { deps } = fakes({
      grade: async (_t, p) => (n++ === 0 ? null : p.map((_, i) => (i === 0 ? 0 : 1))),
      planMore: async () => [],
    });
    const { final } = await run(deps);
    const firstUngraded = final.rows.findIndex((r) => r.score === null);
    if (firstUngraded >= 0) {
      expect(final.rows.slice(0, firstUngraded).every((r) => (r.score ?? 0) >= 1)).toBe(true);
    }
    expect(final.graded).toBe(CANDIDATES - 10);
  });

  it("survives a failed sub-search and one from another index version", async () => {
    const { deps } = fakes({ plan: async () => ({ token: "t", queries: ["zzz", "b"] }) });
    const mixed: SearchApi = async (q) =>
      q.startsWith("q=b&") ? response([599], 2) : searchApi(q);
    const { final } = await run({ ...deps, search: mixed });
    expect(final.notes.join()).toContain("Some of the searches failed");
    expect(final.rows.length).toBeGreaterThan(0);
  });

  it("ends with an empty list when nothing is found", async () => {
    const { deps } = fakes();
    const { final } = await run({ ...deps, search: async () => response([]) });
    expect(final).toMatchObject({ step: "done", rows: [], found: 0 });
  });
});

describe("runs kept across pages", () => {
  const get = (q: QueryClient) => q.getQueryData<DeepRun>(deepKey(QUESTION));

  it("stores progress and the finished list, and runs a question once at a time", async () => {
    const queries = new QueryClient();
    const plan = vi.fn(async () => ({ token: "t", queries: [] }));
    const { deps } = fakes({ plan });
    await Promise.all([startDeep(queries, deps, QUESTION), startDeep(queries, deps, QUESTION)]);
    expect(plan).toHaveBeenCalledTimes(1);
    expect(get(queries)).toMatchObject({ status: "done", state: { step: "done" } });
  });

  it("stops on request and keeps what it had", async () => {
    const queries = new QueryClient();
    const { deps } = fakes({
      grade: async (_t, _p, signal) => {
        cancelDeep(QUESTION);
        signal.throwIfAborted();
        return null;
      },
    });
    await startDeep(queries, deps, QUESTION);
    const got = get(queries);
    expect(got?.status).toBe("cancelled");
    expect(got?.state?.rows.length).toBeGreaterThan(0);
  });

  it("says why a run was refused", async () => {
    const queries = new QueryClient();
    const { deps } = fakes({
      plan: async () => {
        throw new DeepRefusal(429, "used up");
      },
    });
    await startDeep(queries, deps, QUESTION);
    expect(get(queries)).toMatchObject({ status: "failed", error: "used up" });
  });
});

describe("the Worker's calls", () => {
  const signal = new AbortController().signal;

  it("sends bounded texts and rejects grades that do not line up", async () => {
    const sent: { path: string; body: { papers: { title: string; abstract: string }[] } }[] = [];
    const api = httpDeepApi(async (path, init) => {
      sent.push({ path, body: JSON.parse(String(init.body)) });
      return Response.json({ scores: [1] });
    });
    const long = { title: "t ".repeat(400), abstract: "a ".repeat(2000) };
    expect(await api.grade("t", [long], signal)).toEqual([1]);
    expect(await api.grade("t", [long, long], signal)).toBeNull();
    expect(sent[0]?.path).toBe("/v1/deep/grade");
    expect(sent[0]?.body.papers[0]?.title.length).toBeLessThanOrEqual(300);
    expect(sent[0]?.body.papers[0]?.abstract.length).toBeLessThanOrEqual(1500);
  });

  it("turns refusals into plain sentences", async () => {
    const refuse = (status: number, title: string) =>
      httpDeepApi(async () => Response.json({ title }, { status }))
        .plan(QUESTION, signal)
        .catch((e: Error) => e.message);
    expect(await refuse(404, "Not found")).toContain("not available");
    expect(await refuse(429, "Daily AI budget exhausted")).toContain("allowance is used up");
    expect(await refuse(429, "Too many requests")).toContain("three deep searches");
    expect(await refuse(500, "Internal error")).toContain("Try again");
  });

  it("labels grades and progress in words", () => {
    expect([null, 0.6, 1.5, 2.9].map(gradeLabel)).toEqual([
      undefined,
      "Related",
      "Good match",
      "Strong match",
    ]);
    const s = { step: "grade", round: 2, graded: 70, toGrade: 90 } as DeepState;
    expect(progressText(s)).toBe("Reading abstracts again: 70 of 90…");
  });
});

describe("stored model answers (evaluation)", () => {
  const paper = (n: number) => ({ title: `T${n}`, abstract: `A${n}` });
  function setup() {
    const kept = new Map<string, Entry>();
    const calls: { model: string; papers: number }[] = [];
    const store = {
      get: (k: string) => kept.get(k),
      add: (es: readonly Entry[]) => {
        for (const e of es) kept.set(e.key, e);
      },
    };
    const call = async (model: string, input: unknown) => {
      const qs = (input as { questions?: Record<string, unknown> }).questions;
      calls.push({ model, papers: qs ? Object.keys(qs).length : 0 });
      if (qs === undefined)
        return {
          choices: [{ message: { content: '{"searches":["graph search","trees"]}' } }],
          usage: { neurons: 2 },
        };
      const answers = Object.fromEntries(Object.keys(qs).map((k, i) => [k, { score: i / 2 }]));
      return { answers, usage: { input_tokens: 1000 } };
    };
    return { store, call, calls };
  }
  const signal = new AbortController().signal;

  it("asks only for answers it does not have, and still counts their cost", async () => {
    const { store, call, calls } = setup();
    const first = cachedDeepApi("q", store, call);
    expect((await first.api.plan("q", signal)).queries).toEqual(["graph search", "trees"]);
    expect(await first.api.grade("", [paper(1), paper(2)], signal)).toEqual([0, 0.5]);
    const second = cachedDeepApi("q", store, call);
    await second.api.plan("q", signal);
    expect(await second.api.grade("", [paper(2), paper(3)], signal)).toEqual([0.5, 0]);
    expect(calls.map((c) => c.papers)).toEqual([0, 2, 1]);
    expect(first.cost()).toBeCloseTo(2 + 3.455);
    expect(second.cost()).toBeCloseTo(2 + 3.455 / 2 + 3.455);
  });

  it("does not share grades between questions", async () => {
    const { store, call, calls } = setup();
    await cachedDeepApi("q", store, call).api.grade("", [paper(1)], signal);
    await cachedDeepApi("other", store, call).api.grade("", [paper(1)], signal);
    expect(calls).toHaveLength(2);
  });
});
