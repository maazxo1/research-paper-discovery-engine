import { buildIndex } from "@rpde/index-builder";
import { fixtureCorpus } from "@rpde/index-builder/fixture";
import {
  BLOCK_DOCS,
  FEATURE_CHUNK_DOCS,
  type Features,
  paperKey,
  paths,
  writeFeatureChunk,
  writeModel,
  writePrior,
} from "@rpde/index-format";
import { beforeAll, describe, expect, it } from "vitest";
import {
  AssetReadError,
  type AssetSource,
  BudgetedSource,
  fetchSource,
  HotSet,
  type IndexHandle,
  IndexUnavailableError,
  memorySource,
  openIndex,
  PaperReader,
  pickByBlock,
  ReadBudgetError,
  similarReasons,
} from "../src/index.js";

const corpus = fixtureCorpus();
const built = buildIndex(corpus, {
  indexVersion: 1,
  builtAt: "2026-12-23T00:00:00Z",
  gitSha: "test",
  snapshot: "fixture",
  skipAnnGate: true,
});
const enc = (o: unknown): Uint8Array => new TextEncoder().encode(JSON.stringify(o));
const files = [...built.files, { path: paths.manifest, bytes: enc(built.manifest) }];

/** Counts reads per path, so tests can assert on exactly what was fetched. */
function counting(src: AssetSource): AssetSource & { reads: string[] } {
  const reads: string[] = [];
  return {
    reads,
    get: (p) => {
      reads.push(p);
      return src.get(p);
    },
  };
}

let index: IndexHandle;
beforeAll(async () => {
  index = await openIndex(memorySource(files));
});

describe("openIndex", () => {
  it("opens a valid index", () => {
    expect(index.v).toBe(1);
    expect(index.manifest.corpus.n_docs).toBe(600);
  });

  it("refuses a missing, malformed or incompatible manifest", async () => {
    const reason = async (src: AssetSource) =>
      openIndex(src).then(
        () => "opened",
        (e: unknown) => (e instanceof IndexUnavailableError ? e.reason : String(e)),
      );
    expect(await reason(memorySource([]))).toBe("no-index");
    const bad = (bytes: Uint8Array) => memorySource([{ path: paths.manifest, bytes }]);
    expect(await reason(bad(enc({ nope: 1 })))).toBe("bad-manifest");
    expect(await reason(bad(new Uint8Array([0x7b, 0xff])))).toBe("bad-manifest");
    expect(await reason(bad(enc({ ...built.manifest, format_version: 1 })))).toBe("bad-manifest");
    expect(await reason(bad(enc({ ...built.manifest, tokenizer_version: "old" })))).toBe(
      "tokenizer-mismatch",
    );
  });
});

describe("sources", () => {
  it("fetchSource maps 404 to null and other failures to AssetReadError", async () => {
    const fetcher = {
      fetch: async (url: string) => {
        const status = url.endsWith("/a.bin") ? 200 : url.endsWith("/missing.bin") ? 404 : 500;
        return {
          ok: status === 200,
          status,
          arrayBuffer: async () => new Uint8Array([1, 2]).buffer,
        };
      },
    };
    const src = fetchSource(fetcher, "https://assets.local");
    expect(await src.get("a.bin")).toEqual(new Uint8Array([1, 2]));
    expect(await src.get("missing.bin")).toBeNull();
    await expect(src.get("broken.bin")).rejects.toBeInstanceOf(AssetReadError);
  });

  it("BudgetedSource refuses reads past the read or byte limit, and logs every read", async () => {
    const src = memorySource([
      { path: "a", bytes: new Uint8Array(600) },
      { path: "b", bytes: new Uint8Array(600) },
    ]);
    const byReads = new BudgetedSource(src, { maxReads: 2, maxBytes: 1e9 });
    await byReads.get("a");
    expect(byReads.canRead()).toBe(true);
    await byReads.get("nope");
    expect(byReads.canRead()).toBe(false);
    await expect(byReads.get("b")).rejects.toMatchObject({ limit: "reads" });
    expect(byReads.readLog).toEqual([
      { path: "a", bytes: 600 },
      { path: "nope", bytes: 0 },
    ]);

    const byBytes = new BudgetedSource(src, { maxReads: 10, maxBytes: 1000 });
    await byBytes.get("a");
    await byBytes.get("b"); // started under the limit, so it completes
    expect(byBytes.bytes).toBe(1200);
    await expect(byBytes.get("a")).rejects.toBeInstanceOf(ReadBudgetError);
  });
});

describe("HotSet", () => {
  // An index with 8 feature chunks: the fixture's real chunk 0 plus 7 small synthetic ones.
  const record: Features = {
    year: 2020,
    field: 1,
    subfield: 0,
    flags: 0,
    citesLog: 1,
    velocity: 2,
    citerankP: 3,
    pagerankP: 4,
    citePctlAge: 5,
    venuePrior: 6,
  };
  const multi = (): { handle: IndexHandle; src: ReturnType<typeof counting> } => {
    const extra = Array.from({ length: 7 }, (_, i) => ({
      path: paths.feature(1, i + 1),
      bytes: writeFeatureChunk(Array(4).fill({ ...record, citesLog: i + 1 })),
    }));
    const manifest = { ...built.manifest, features: { ...built.manifest.features, n_chunks: 8 } };
    return { handle: { manifest, v: 1 }, src: counting(memorySource([...files, ...extra])) };
  };
  const docsIn = (chunks: number[]) => chunks.map((c) => c * FEATURE_CHUNK_DOCS + 1);

  it("loads stage 1 plus 2 chunks first, then 4 per request, flagging warming", async () => {
    const { handle, src } = multi();
    const hot = new HotSet(handle, src);
    const all = docsIn([0, 1, 2, 3, 4, 5, 6, 7]);

    const r1 = await hot.prepare(all);
    expect(r1.warming).toBe(true);
    expect(r1.loaded).toEqual([paths.centroids(1), paths.feature(1, 0), paths.feature(1, 1)]);
    expect(hot.ready).toBe(true);
    expect(hot.centroids.k).toBe(5);

    const r2 = await hot.prepare(all);
    expect(r2.loaded).toHaveLength(4);
    expect(r2.warming).toBe(true);
    const r3 = await hot.prepare(all);
    expect(r3.loaded).toEqual([paths.feature(1, 6), paths.feature(1, 7)]);
    expect(r3.warming).toBe(false);
    expect((await hot.prepare(all)).loaded).toEqual([]);
    expect(hot.chunkOf(3 * FEATURE_CHUNK_DOCS + 1)?.citesLog(1)).toBe(3);
    expect(src.reads).toHaveLength(9); // centroids, 8 chunks: each read exactly once
    expect(new Set(src.reads).size).toBe(9);
  });

  it("only loads chunks the request needs, and ignores ids past the last chunk", async () => {
    const { handle } = multi();
    const hot = new HotSet(handle, multi().src);
    const r = await hot.prepare(docsIn([5, 99]));
    expect(r.loaded.filter((p) => p.includes("/feat/"))).toEqual([paths.feature(1, 5)]);
    expect(r.warming).toBe(false);
  });

  it("concurrent requests share loads", async () => {
    const { handle, src } = multi();
    const hot = new HotSet(handle, src);
    const before = src.reads.length;
    await Promise.all([
      hot.prepare(docsIn([0, 1])),
      hot.prepare(docsIn([0, 1])),
      hot.prepare(docsIn([1])),
    ]);
    const after = src.reads.slice(before);
    expect(after.sort()).toEqual(
      [paths.centroids(1), paths.feature(1, 0), paths.feature(1, 1)].sort(),
    );
  });

  it("a failed stage 1 can be retried", async () => {
    let fail = true;
    const inner = memorySource(files);
    const flaky: AssetSource = {
      get: (p) =>
        fail && p === paths.centroids(1) ? Promise.reject(new Error("network")) : inner.get(p),
    };
    const hot = new HotSet(index, flaky);
    await expect(hot.prepare()).rejects.toThrow("network");
    fail = false;
    await hot.prepare();
    expect(hot.ready).toBe(true);
  });

  describe("citation levels", () => {
    it("loads one file, once, for every paper", async () => {
      const src = counting(memorySource(files));
      const hot = new HotSet({ manifest: built.manifest, v: 1 }, src);
      const [a, b] = await Promise.all([hot.loadPrior(), hot.loadPrior()]);
      expect(b).toBe(a);
      expect(a?.n).toBe(built.manifest.corpus.n_docs);
      expect(src.reads).toEqual([paths.prior(1)]);
      await hot.loadPrior();
      expect(src.reads).toHaveLength(1);
    });

    it("gives null without the manifest entry, and rejects then retries a bad file", async () => {
      const { prior: _, ...older } = built.manifest;
      const src = counting(memorySource(files));
      expect(await new HotSet({ manifest: older, v: 1 }, src).loadPrior()).toBeNull();
      expect(src.reads).toHaveLength(0);
      const short = files.map((f) =>
        f.path === paths.prior(1) ? { ...f, bytes: writePrior(new Uint8Array(3)) } : f,
      );
      const broken = counting(memorySource(short));
      const hot = new HotSet({ manifest: built.manifest, v: 1 }, broken);
      await expect(hot.loadPrior()).rejects.toThrow(/3 citation levels/);
      await expect(hot.loadPrior()).rejects.toThrow(/3 citation levels/);
      expect(broken.reads).toHaveLength(2);
    });
  });

  describe("learned ranker", () => {
    const stump = (version: string) =>
      writeModel({
        meta: { modelVersion: version, features: ["a", "b"], asOfYear: 2026 },
        forest: {
          nFeatures: 2,
          roots: Int32Array.from([0]),
          feature: Int16Array.from([1, -1, -1]),
          threshold: Float64Array.from([0.5, 0, 0]),
          left: Int32Array.from([1, -1, -1]),
          right: Int32Array.from([2, -1, -1]),
          defaultLeft: Uint8Array.from([1, 0, 0]),
          missing: Uint8Array.from([2, 0, 0]),
          value: Float64Array.from([0, -1, 1]),
        },
      });
    const ltr = { model_version: "m1", n_trees: 1, features: ["a", "b"] };
    const withModel = (bytes: Uint8Array, manifestLtr: typeof ltr | null = ltr) => {
      const src = counting(memorySource([...files, { path: paths.model(1), bytes }]));
      const manifest = { ...built.manifest, ...(manifestLtr === null ? {} : { ltr: manifestLtr }) };
      const handle: IndexHandle = { manifest, v: 1 };
      return { hot: new HotSet(handle, src), src };
    };

    it("loads the model once and shares concurrent loads", async () => {
      const { hot, src } = withModel(stump("m1"));
      const [a, b] = await Promise.all([hot.loadModel(), hot.loadModel()]);
      expect(a).not.toBeNull();
      expect(b).toBe(a);
      expect(hot.model).toBe(a);
      await hot.loadModel();
      expect(src.reads.filter((p) => p === paths.model(1))).toHaveLength(1);
    });

    it("returns null without reading when the index ships no model", async () => {
      const { hot, src } = withModel(stump("m1"), null);
      expect(await hot.loadModel()).toBeNull();
      expect(src.reads).toHaveLength(0);
    });

    it("refuses, and remembers refusing, a model that contradicts the manifest", async () => {
      const { hot, src } = withModel(stump("other"));
      expect(await hot.loadModel()).toBeNull();
      expect(hot.modelRejected).toMatch(/not the manifest's m1/);
      expect(await hot.loadModel()).toBeNull();
      expect(src.reads.filter((p) => p === paths.model(1))).toHaveLength(1);
    });

    it("retries after a read failure", async () => {
      let fail = true;
      const inner = memorySource([...files, { path: paths.model(1), bytes: stump("m1") }]);
      const src: AssetSource = {
        get: (p) =>
          fail && p === paths.model(1) ? Promise.reject(new Error("network")) : inner.get(p),
      };
      const hot = new HotSet({ manifest: { ...built.manifest, ltr }, v: 1 }, src);
      await expect(hot.loadModel()).rejects.toThrow("network");
      fail = false;
      expect(await hot.loadModel()).not.toBeNull();
    });
  });
});

describe("PaperReader", () => {
  const reader = () => new PaperReader(index, memorySource(files));

  it("reads the top result's card block first when cards are shown progressively", async () => {
    const src = counting(memorySource(files));
    let inFlight = 0;
    let maxInFlightBeforeFirst = 0;
    let firstDone = false;
    const tracked: AssetSource = {
      get: async (p) => {
        inFlight++;
        if (!firstDone) maxInFlightBeforeFirst = Math.max(maxInFlightBeforeFirst, inFlight);
        try {
          return await src.get(p);
        } finally {
          inFlight--;
        }
      },
    };
    const seen: number[][] = [];
    // Display order: the top result (550) is in block 1, the second (3) in block 0.
    const got = await new PaperReader(index, tracked).cardsOf([550, 3, 560], (cards) => {
      firstDone = true;
      seen.push([...cards.keys()].sort((a, b) => a - b));
    });
    const cardReads = src.reads.filter((p) => p.includes("/card/"));
    expect(cardReads).toEqual([paths.card(index.v, 1), paths.card(index.v, 0)]);
    expect(maxInFlightBeforeFirst).toBe(1); // the lead block is read on its own
    expect(seen).toEqual([
      [550, 560],
      [3, 550, 560],
    ]);
    expect([...got.cards.keys()].sort((a, b) => a - b)).toEqual([3, 550, 560]);
    expect(got.partial).toBe(false);
  });

  it("resolves every paper by its public key and its other ids", async () => {
    const r = reader();
    for (const d of corpus.docs) {
      expect(await r.resolve(paperKey(d))).toBe(d.docId);
      if (d.doi) expect(await r.resolve(`https://doi.org/${d.doi}`)).toBe(d.docId);
      if (d.openalexId) expect(await r.resolve(`W${d.openalexId}`)).toBe(d.docId);
    }
    expect(await r.resolve("W1")).toBeNull();
    expect(await r.resolve("not a key")).toBeNull();
  });

  it("returns the paper page data with ranked neighbours", async () => {
    const r = reader();
    for (const d of corpus.docs.filter((x) => x.docId % 37 === 0)) {
      const p = await r.paper(paperKey(d), { neighbours: 5 });
      if (p === null) throw new Error(`no paper for ${paperKey(d)}`);
      expect(p.key).toBe(paperKey(d));
      expect(p.title).toBe(d.title);
      expect(p.abstract).toBe(d.abstract);
      expect(p.authorList).toEqual(d.authors.slice(0, 10));
      expect(p.nAuthors).toBe(d.authors.length);
      expect(p.year).toBe(d.year);
      expect(p.ids.doi).toBe(d.doi || null);
      expect(p.retracted).toBe(d.docId === 13);

      const outs = new Set<number>();
      const ins = new Set<number>();
      for (let i = 0; i < corpus.edges.src.length; i++) {
        const s = corpus.edges.src[i] as number;
        const t = corpus.edges.dst[i] as number;
        if (s === t) continue;
        if (s === d.docId) outs.add(t);
        if (t === d.docId) ins.add(s);
      }
      expect(p.references.total).toBe(outs.size);
      expect(p.citations.total).toBe(ins.size);
      expect(p.references.items).toHaveLength(Math.min(5, outs.size));
      const expectCiters = [...ins]
        .sort(
          (a, b) => (corpus.docs[b]?.citerankP ?? 0) - (corpus.docs[a]?.citerankP ?? 0) || a - b,
        )
        .slice(0, 5)
        .map((x) => paperKey(corpus.docs[x] as (typeof corpus.docs)[number]));
      expect(p.citations.items.map((c) => c.key)).toEqual(expectCiters);

      const sim = corpus.arrays.sim;
      if (sim === undefined) throw new Error("fixture has no similar papers");
      const mine = [...sim.src.keys()]
        .filter((e) => sim.src[e] === d.docId)
        .map((e) => ({
          doc: sim.dst[e] as number,
          score: sim.score[e] as number,
          comp: sim.comp[e] as number,
        }))
        .sort((x, y) => y.score - x.score || x.doc - y.doc);
      expect(p.similar.total).toBe(mine.length);
      expect(p.similar.items.map((c) => c.key)).toEqual(
        mine.slice(0, 5).map((e) => paperKey(corpus.docs[e.doc] as (typeof corpus.docs)[number])),
      );
      expect(p.similar.items.map((c) => c.reasons)).toEqual(
        mine.slice(0, 5).map((e) => similarReasons(e.comp)),
      );
      for (let i = 1; i < p.references.items.length; i++) {
        expect(p.references.items[i]?.cites).toBeLessThanOrEqual(
          p.references.items[i - 1]?.cites ?? 0,
        );
      }
    }
  });

  it("returns null for unknown keys", async () => {
    expect(await reader().paper("oa:W77")).toBeNull();
  });

  it("degrades to a partial neighbour list when the read budget runs out", async () => {
    // Paper in block 0 citing papers in block 1: idmap + card + doc + graph = 4 reads.
    const d = corpus.docs.find((x) => {
      if (x.docId >= BLOCK_DOCS) return false;
      for (let i = 0; i < corpus.edges.src.length; i++) {
        if (corpus.edges.src[i] === x.docId && (corpus.edges.dst[i] as number) >= BLOCK_DOCS)
          return true;
      }
      return false;
    });
    if (d === undefined) throw new Error("fixture has no cross-block reference");
    const src = new BudgetedSource(memorySource(files), { maxReads: 4, maxBytes: 1e9 });
    const p = await new PaperReader(index, src).paper(paperKey(d), { neighbours: 50 });
    expect(p?.title).toBe(d.title);
    expect(p?.references.partial).toBe(true);
    expect(src.reads).toBe(4);
  });

  it("builds an ego graph whose citation edges are exactly the corpus edges it covers", async () => {
    const cited = new Map<number, number>();
    for (const d of corpus.edges.dst) cited.set(d, (cited.get(d) ?? 0) + 1);
    const top = [...cited].sort((a, b) => b[1] - a[1])[0]?.[0] as number;
    const d = corpus.docs.find((x) => x.docId === top);
    if (d === undefined) throw new Error("fixture has no cited paper");
    const g = await reader().ego(paperKey(d));
    if (g === null) throw new Error("ego graph missing");
    expect(g.nodes[0]).toMatchObject({ doc: top, roles: ["center"] });
    expect(g.nodes[0]?.paper?.title).toBe(d.title);
    const inGraph = new Set(g.nodes.map((n) => n.doc));
    const real = new Set<string>();
    for (let i = 0; i < corpus.edges.src.length; i++) {
      const [a, b] = [corpus.edges.src[i] as number, corpus.edges.dst[i] as number];
      if (a !== b && inGraph.has(a) && inGraph.has(b)) real.add(`${a}>${b}`);
    }
    const got = g.edges.filter((e) => e.kind === "cites").map((e) => `${e.from}>${e.to}`);
    expect(new Set(got).size).toBe(got.length);
    for (const e of got) expect(real.has(e), e).toBe(true);
    // The fixture spans two blocks, both under the link-block cap: every edge is there.
    expect(g.edgesPartial).toBe(false);
    expect(new Set(got)).toEqual(real);
    expect(await reader().ego("oa:W77")).toBeNull();
  });

  it("gives each paper's citation lists, matching the corpus edges", async () => {
    const r = reader();
    for (const doc of [0, 3, BLOCK_DOCS + 5, corpus.docs.length - 1]) {
      const out: number[] = [];
      const inn: number[] = [];
      for (let i = 0; i < corpus.edges.src.length; i++) {
        if (corpus.edges.src[i] === doc) out.push(corpus.edges.dst[i] as number);
        if (corpus.edges.dst[i] === doc) inn.push(corpus.edges.src[i] as number);
      }
      const l = await r.links(doc);
      expect([...l.out]).toEqual([...new Set(out)].sort((a, b) => a - b));
      expect([...l.in]).toEqual([...new Set(inn)].sort((a, b) => a - b));
    }
    await expect(r.links(-1)).rejects.toThrow(RangeError);
    await expect(r.links(corpus.docs.length)).rejects.toThrow(RangeError);
  });

  it("pickByBlock prefers the fullest blocks", () => {
    expect(pickByBlock([1, 600, 601, 602, 3], 4)).toEqual([600, 601, 602, 1]);
    expect(pickByBlock([], 4)).toEqual([]);
  });
});

describe("similarReasons", () => {
  it("names each signal whose bucket is medium or high", () => {
    expect(similarReasons(0)).toEqual([]);
    expect(similarReasons(0b01_01_01)).toEqual([]);
    expect(similarReasons(0b10_00_11)).toEqual(["cited-together", "similar-text"]);
    expect(similarReasons(0b00_10_00)).toEqual(["shared-references"]);
  });
});

describe("PaperReader.abstractsOf", () => {
  it("reads the fullest blocks first, within the limit, and skips what it cannot read", async () => {
    const got: string[] = [];
    const memory = memorySource(files);
    const reader = (fail = false) =>
      new PaperReader(index, {
        get: async (p) => {
          got.push(p);
          if (fail && p.includes("/docs/")) throw new Error("offline");
          return memory.get(p);
        },
      });
    // Block 0 holds three of the docs, block 1 one of them.
    const docs = [550, 3, 7, 7, 9];
    expect([...(await reader().abstractsOf(docs, 1)).keys()].sort((a, b) => a - b)).toEqual([
      3, 7, 9,
    ]);
    expect(got).toHaveLength(1);
    const all = await reader().abstractsOf(docs, 5);
    expect(all.size).toBe(4);
    expect(all.get(550)).toBe(corpus.docs[550]?.abstract);
    expect((await reader(true).abstractsOf(docs, 5)).size).toBe(0);
  });
});
