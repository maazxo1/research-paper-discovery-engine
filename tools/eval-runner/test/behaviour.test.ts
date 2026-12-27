import { HotSet, memorySource, openIndex } from "@rpde/index-access";
import { buildIndex } from "@rpde/index-builder";
import { fixtureCorpus } from "@rpde/index-builder/fixture";
import { paths } from "@rpde/index-format";
import { plan } from "@rpde/query-parser";
import { AccumulatorPool } from "@rpde/search";
import { describe, expect, it } from "vitest";
import { type BehaviourCase, evaluate, rankOf, THRESHOLDS } from "../src/behaviour.js";
import { quickSearch } from "../src/quick.js";

describe("evaluate", () => {
  it("counts a case as passed only within its kind's rank", () => {
    const cases: BehaviourCase[] = [
      { qid: 0, kind: "title", query: "a", expect: 1 },
      { qid: 1, kind: "title", query: "b", expect: 2 },
      { qid: 2, kind: "author", query: "c", expect: 3 },
    ];
    const r = evaluate(cases, [1, 2, null]);
    expect(r.title).toMatchObject({ cases: 2, passed: 1, rate: 0.5, ok: false });
    expect(r.title.failures).toEqual([{ qid: 1, query: "b", rank: 2 }]);
    expect(r.author).toMatchObject({ cases: 1, passed: 0, ok: false });
    expect(rankOf([5, 6, 7], 7)).toBe(3);
    expect(rankOf([5], 7)).toBeNull();
  });
});

describe("behaviour on the fixture index (lexical only: fixture vectors are random)", () => {
  // Each fixture abstract appears three times ("X", "Revisiting X", "On X"); only the first
  // copies have a title no other paper shares token for token.
  const corpus = fixtureCorpus();
  const built = buildIndex(corpus, {
    indexVersion: 1,
    builtAt: "2026-12-24T00:00:00Z",
    gitSha: "test",
    snapshot: "fixture",
    skipAnnGate: true,
  });
  const source = memorySource([
    ...built.files,
    { path: paths.manifest, bytes: new TextEncoder().encode(JSON.stringify(built.manifest)) },
  ]);
  const firstCopies = corpus.docs.filter((d) => d.docId < 200 && d.title.split(" ").length >= 5);
  const longest = (title: string): string[] =>
    title
      .split(/\s+/)
      .filter((w) => /^[A-Za-z][A-Za-z-]{3,}$/.test(w))
      .sort((a, b) => b.length - a.length || a.localeCompare(b))
      .slice(0, 2);
  const cases: BehaviourCase[] = [
    ...firstCopies.slice(0, 60).map((d, i) => ({
      qid: i,
      kind: "title" as const,
      query: d.title,
      expect: d.docId,
    })),
    ...firstCopies.slice(60, 120).map((d, i) => ({
      qid: 60 + i,
      kind: "author" as const,
      query: `${(d.authors[0] ?? "").split(" ").at(-1)} ${longest(d.title).join(" ")}`,
      expect: d.docId,
    })),
  ];

  it("meets the behaviour thresholds", async () => {
    const handle = await openIndex(source);
    const hot = new HotSet(handle, source);
    await hot.prepare();
    const pool = new AccumulatorPool();
    const ranks: (number | null)[] = [];
    for (const c of cases) {
      const r = await quickSearch(source, handle, hot, plan(c.query), null, pool);
      ranks.push(
        rankOf(
          r.fusedNoDiv.map((e) => e.id),
          c.expect,
        ),
      );
    }
    const report = evaluate(cases, ranks);
    expect(report.title.cases).toBe(60);
    expect(report.author.cases).toBe(60);
    expect(report.title.rate, JSON.stringify(report.title.failures)).toBeGreaterThanOrEqual(
      THRESHOLDS.title.minPass,
    );
    expect(report.author.rate, JSON.stringify(report.author.failures)).toBeGreaterThanOrEqual(
      THRESHOLDS.author.minPass,
    );
  });
});
