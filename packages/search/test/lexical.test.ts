import { termHash, termPack } from "@rpde/codecs";
import { type AssetSource, BudgetedSource } from "@rpde/index-access";
import { decodePostingList, NO_TAIL, PackReader, paths, TailFileReader } from "@rpde/index-format";
import { plan } from "@rpde/query-parser";
import { analyze } from "@rpde/tokenizer";
import * as fc from "fast-check";
import { beforeAll, describe, expect, it } from "vitest";
import { Accumulator, searchLexical } from "../src/index.js";
import { type FixtureIndex, fixtureIndex } from "./fixture-index.js";

let fx: FixtureIndex;
/** Heads large enough that no list has a tail, so the remaining-gain bound can reach 0. */
let noTails: FixtureIndex;
beforeAll(async () => {
  fx = await fixtureIndex();
  noTails = await fixtureIndex({ headCapBytes: 1 << 20, packP99Bytes: 1 << 20 });
});

/** Every posting of a term (head + tail), straight from the files: the exact reference. */
async function fullList(
  term: string,
  ix: FixtureIndex = fx,
): Promise<{ doc: number; impact: number; title: boolean }[]> {
  const v = ix.handle.v;
  const n = ix.handle.manifest.lexical.n_packs;
  const pack = new PackReader(
    (await ix.source.get(paths.pack(v, termPack(term, n)))) as Uint8Array,
  );
  const e = pack.find(termHash(term));
  if (e === null) return [];
  const out: { doc: number; impact: number; title: boolean }[] = [];
  const add = (bytes: Uint8Array): void => {
    for (const s of decodePostingList(bytes)) {
      for (let i = 0; i < s.docIds.length; i++) {
        const d = s.docIds[i] as number;
        out.push({ doc: d, impact: s.impact, title: Boolean(s.title[i]) });
      }
    }
  };
  add(pack.head(e));
  if (e.tailFile !== NO_TAIL) {
    const t = new TailFileReader((await ix.source.get(paths.tail(v, e.tailFile))) as Uint8Array);
    add(t.list(e.tailOff, e.tailLen));
  }
  return out;
}

async function exact(
  query: string,
  k: number,
  ix: FixtureIndex = fx,
): Promise<{ ids: number[]; scores: Map<number, number> }> {
  const scores = new Map<number, number>();
  for (const t of plan(query).lexTerms) {
    for (const p of await fullList(t.term, ix)) {
      if (t.titleOnly && !p.title) continue;
      scores.set(p.doc, (scores.get(p.doc) ?? 0) + p.impact);
    }
  }
  const ids = [...scores]
    .sort((a, b) => b[1] - a[1] || a[0] - b[0])
    .slice(0, k)
    .map(([d]) => d);
  return { ids, scores };
}

const QUERIES = [
  "kv cache compression",
  "language models",
  "graph neural networks for recommendation",
  "title:attention author:smith",
  "reinforcement learning from human feedback",
  "v:neurips diffusion",
];

describe("searchLexical", () => {
  it("matches exhaustive scoring exactly when the top k never fills", async () => {
    for (const q of QUERIES) {
      const p = plan(q);
      // k above the corpus size: nothing can be skipped, so every posting is read.
      const got = await searchLexical(fx.source, fx.handle, p.lexTerms, { k: 1000, maxTails: 99 });
      const ref = await exact(q, 1000);
      expect([...got.ids], q).toEqual(ref.ids);
      for (const [i, d] of got.ids.entries()) expect(got.scores[i]).toBe(ref.scores.get(d));
    }
  });

  it("returns the exact top-k set, with partial scores never above exact ones", async () => {
    for (const q of QUERIES) {
      const p = plan(q);
      const got = await searchLexical(fx.source, fx.handle, p.lexTerms, { k: 50, maxTails: 99 });
      const ref = await exact(q, 50);
      const refKth = ref.scores.get(ref.ids.at(-1) as number) ?? 0;
      expect(got.ids.length, q).toBe(ref.ids.length);
      for (const [i, d] of got.ids.entries()) {
        expect(ref.scores.get(d) ?? 0, q).toBeGreaterThanOrEqual(refKth);
        expect(got.scores[i] as number).toBeLessThanOrEqual(ref.scores.get(d) ?? 0);
      }
    }
  });

  it("early termination keeps exactly the top-k set", async () => {
    let stopped = 0;
    for (const ix of [fx, noTails]) {
      for (const q of QUERIES) {
        for (const k of [1, 2, 3, 5, 10]) {
          const p = plan(q);
          const got = await searchLexical(ix.source, ix.handle, p.lexTerms, {
            k,
            maxTails: 99,
            checkEvery: 1,
          });
          const ref = await exact(q, k, ix);
          if (got.stats.earlyStop) stopped++;
          // Ties at the kth score may resolve to different documents; compare scores of the set.
          const refKth = ref.scores.get(ref.ids.at(-1) as number) ?? 0;
          for (const d of got.ids) {
            expect(ref.scores.get(d) ?? 0, `${q} k=${k}`).toBeGreaterThanOrEqual(refKth);
          }
          expect(got.ids.length).toBe(ref.ids.length);
        }
      }
    }
    expect(stopped).toBeGreaterThan(0);
  });

  it("titleOnly terms count title postings only, and title hits are reported", async () => {
    const p = plan("title:cache");
    const got = await searchLexical(fx.source, fx.handle, p.lexTerms, { k: 600, maxTails: 99 });
    expect(got.ids.length).toBeGreaterThan(0);
    for (let i = 0; i < got.ids.length; i++) {
      const d = fx.corpus.docs[got.ids[i] as number];
      expect(analyze(d?.title ?? "").some((t) => t.term === "cach")).toBe(true);
      expect(got.titleHits[i]).toBe(1);
    }
  });

  it("applies exclusions and accept filters before ranking", async () => {
    const p = plan("language models -cache");
    const got = await searchLexical(fx.source, fx.handle, p.lexTerms, {
      k: 600,
      maxTails: 99,
      excludeGroups: p.excludeGroups,
      accept: (d) => (fx.corpus.docs[d]?.year ?? 0) >= 2020,
    });
    const cache = new Set((await fullList("cach")).map((x) => x.doc));
    expect(got.stats.partialExclusion).toBe(false);
    expect(got.ids.length).toBeGreaterThan(0);
    for (const d of got.ids) {
      expect(cache.has(d)).toBe(false);
      expect(fx.corpus.docs[d]?.year).toBeGreaterThanOrEqual(2020);
    }
  });

  it("excludes a paper only when it has every term of a group", async () => {
    const run = (excludeGroups: string[][]) =>
      searchLexical(fx.source, fx.handle, plan("language models").lexTerms, {
        k: 600,
        maxTails: 99,
        excludeGroups,
      });
    const docs = async (t: string) => new Set((await fullList(t)).map((x) => x.doc));
    const [a, b] = [await docs("cach"), await docs("attent")];
    const both = [...a].filter((d) => b.has(d)).sort((x, y) => x - y);
    const sorted = (s: ReadonlySet<number>) => [...s].sort((x, y) => x - y);
    expect(both.length).toBeGreaterThan(0);
    expect(both.length).toBeLessThan(a.size);
    expect(sorted((await run([["cach", "attent"]])).excluded)).toEqual(both);
    expect(sorted((await run([["cach"], ["attent"]])).excluded)).toEqual(
      sorted(new Set([...a, ...b])),
    );
    expect((await run([["cach", "zzzqqq"]])).excluded.size).toBe(0);
  });

  it("reports df, including 0 for unknown terms", async () => {
    const got = await searchLexical(fx.source, fx.handle, plan("cache zzzqqq").lexTerms);
    expect(got.df.get("cach")).toBeGreaterThan(0);
    expect(got.df.get("zzzqqq")).toBe(0);
  });

  it("uses a name guess only when the word is an author more often than a text word", async () => {
    const p = plan("nakamura learning");
    const got = await searchLexical(fx.source, fx.handle, p.lexTerms, {
      nameGuesses: p.nameGuesses,
    });
    expect(got.names).toEqual(["a:nakamura"]);
    // Neither the df the ranker sees nor the search terms change.
    expect([...got.df.keys()]).toEqual(p.lexTerms.map((t) => t.term));
    const top = got.ids[0] as number;
    expect(fx.corpus.docs[top]?.authors.some((a) => a.endsWith("Nakamura"))).toBe(true);
    const without = await searchLexical(fx.source, fx.handle, p.lexTerms);
    expect(without.names).toEqual([]);
    // Every document found without the guess is still scored at least as high with it.
    const now = new Map([...got.ids].map((d, i) => [d, got.scores[i] as number]));
    for (const [i, d] of [...without.ids].entries()) {
      const s = now.get(d);
      if (s !== undefined) expect(s).toBeGreaterThanOrEqual(without.scores[i] as number);
    }
    // A guess whose text word was not searched cannot be compared, so it is not used.
    const blind = await searchLexical(fx.source, fx.handle, plan("learning").lexTerms, {
      nameGuesses: p.nameGuesses,
    });
    expect(blind.names).toEqual([]);
  });

  it("respects the work budget and the read budget", async () => {
    const p = plan("language models learning data training");
    const capped = await searchLexical(fx.source, fx.handle, p.lexTerms, { workBudget: 50 });
    expect(capped.stats.budgetExhausted).toBe(true);
    expect(capped.stats.postings).toBeLessThan(50 + 600);
    const src = new BudgetedSource(fx.source);
    const r = await searchLexical(src, fx.handle, p.lexTerms);
    expect(src.reads).toBe(r.stats.packReads + r.stats.tailReads);
    expect(r.stats.tailReads).toBeLessThanOrEqual(2);
    expect(src.reads).toBeLessThanOrEqual(12 + 2);
  });

  it("missing pack files are skipped, not fatal", async () => {
    const empty: AssetSource = { get: async () => null };
    const r = await searchLexical(empty, fx.handle, plan("cache").lexTerms);
    expect(r.ids.length).toBe(0);
  });

  it("a reused accumulator gives identical results", async () => {
    const acc = new Accumulator(12);
    await fc.assert(
      fc.asyncProperty(fc.constantFrom(...QUERIES), async (q) => {
        const p = plan(q);
        const a = await searchLexical(fx.source, fx.handle, p.lexTerms, { accumulator: acc });
        const b = await searchLexical(fx.source, fx.handle, p.lexTerms);
        expect([...a.ids]).toEqual([...b.ids]);
      }),
      { numRuns: 20 },
    );
  });
});
