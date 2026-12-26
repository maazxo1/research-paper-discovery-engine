/**
 * End-to-end: build the fixture corpus, then read every file back with the production
 * readers and compare against a brute-force reference computed straight from the input.
 */
import { termHash, termPack } from "@rpde/codecs";
import {
  arxivMonth,
  BLOCK_DOCS,
  CardBlockReader,
  CardFlag,
  ClusterReader,
  CODE_BYTES,
  CoreFeatures,
  DocBlockReader,
  decodePostingList,
  GraphBlockReader,
  IdMapReader,
  ImpactFeatures,
  idBucket,
  idKey,
  NO_TAIL,
  PackReader,
  paperKey,
  parsePaperKey,
  paths,
  readCentroids,
  readSuggest,
  suggestPrefix,
  TailFileReader,
} from "@rpde/index-format";
import { analyze, authorTerm, TOKENIZER_VERSION, venueTerms } from "@rpde/tokenizer";
import { beforeAll, describe, expect, it } from "vitest";
import { type BuildResult, buildIndex, GateError, sha256Tree } from "../src/build.js";
import type { LexicalParams } from "../src/lexical.js";
import type { SampleInput } from "../src/load.js";
import { cutAtWord } from "../src/stores.js";
import { fixtureCorpus, rng } from "./fixture.js";

// Small limits, so 600 docs still exercise pruning, tails and several packs.
const LEX: Partial<LexicalParams> = {
  headCapBytes: 64,
  pruneThresholdDf: 400,
  pruneKeep: 300,
  bigramMinDf: 3,
  packP99Bytes: 16 * 1024,
  tailFileBytes: 4 * 1024,
};
const OPTS = {
  indexVersion: 3,
  builtAt: "2026-12-23T00:00:00Z",
  gitSha: "test",
  snapshot: "fixture",
  lexical: LEX,
  skipAnnGate: true,
};

let input: SampleInput;
let out: BuildResult;
let file: (path: string) => Uint8Array;

beforeAll(() => {
  input = fixtureCorpus();
  out = buildIndex(input, OPTS);
  const byPath = new Map(out.files.map((f) => [f.path, f.bytes]));
  file = (p) => {
    const b = byPath.get(p);
    if (b === undefined) throw new Error(`no file ${p}`);
    return b;
  };
});

/** Reference inverted index: term → (doc → in title?), straight from the tokenizer. */
function reference(docs: SampleInput["docs"]): Map<string, Map<number, boolean>> {
  const ref = new Map<string, Map<number, boolean>>();
  const add = (t: string, d: number, title: boolean): void => {
    let m = ref.get(t);
    if (m === undefined) {
      m = new Map();
      ref.set(t, m);
    }
    m.set(d, (m.get(d) ?? false) || title);
  };
  for (const d of docs) {
    for (const t of analyze(d.title)) add(t.term, d.docId, true);
    for (const t of analyze(d.abstract)) add(t.term, d.docId, false);
    for (const a of d.authors) {
      const t = authorTerm(a);
      if (t !== null) add(t, d.docId, false);
    }
    for (const t of venueTerms(d.venue)) add(t, d.docId, false);
  }
  return ref;
}

interface Found {
  readonly df: number;
  readonly tail: boolean;
  readonly docs: Map<number, { impact: number; title: boolean }>;
}

/** A build's lexical files, each opened and verified once. */
interface LexFiles {
  pack(i: number): PackReader;
  tail(i: number): TailFileReader;
}
const opened = new WeakMap<BuildResult, LexFiles>();

function lexFiles(res: BuildResult): LexFiles {
  let lex = opened.get(res);
  if (lex === undefined) {
    const byPath = new Map(res.files.map((f) => [f.path, f.bytes]));
    const once = <T>(open: (bytes: Uint8Array) => T, path: (i: number) => string) => {
      const readers = new Map<number, T>();
      return (i: number): T => {
        const known = readers.get(i);
        if (known !== undefined) return known;
        const reader = open(byPath.get(path(i)) ?? new Uint8Array());
        readers.set(i, reader);
        return reader;
      };
    };
    lex = {
      pack: once(
        (b) => new PackReader(b, { verify: true }),
        (i) => paths.pack(3, i),
      ),
      tail: once(
        (b) => new TailFileReader(b, { verify: true }),
        (i) => paths.tail(3, i),
      ),
    };
    opened.set(res, lex);
  }
  return lex;
}

function postings(term: string, res: BuildResult = out): Found | null {
  const lex = lexFiles(res);
  const pack = lex.pack(termPack(term, res.manifest.lexical.n_packs));
  const e = pack.find(termHash(term));
  if (e === null) return null;
  const docs = new Map<number, { impact: number; title: boolean }>();
  const collect = (bytes: Uint8Array): void => {
    for (const s of decodePostingList(bytes)) {
      Array.from(s.docIds).forEach((d, i) => {
        expect(docs.has(d)).toBe(false);
        docs.set(d, { impact: s.impact, title: Boolean(s.title[i]) });
      });
    }
  };
  collect(pack.head(e));
  if (e.tailFile !== NO_TAIL) {
    collect(lex.tail(e.tailFile).list(e.tailOff, e.tailLen));
  }
  return { df: e.df, tail: e.tailFile !== NO_TAIL, docs };
}

describe("lexical index", () => {
  it("every term is findable with exactly the reference postings", () => {
    const ref = reference(input.docs);
    let checked = 0;
    let prunedTerms = 0;
    let withTail = 0;
    for (const [term, docs] of ref) {
      const got = postings(term);
      if (term.includes(" ") && docs.size < (LEX.bigramMinDf as number)) {
        expect(got, `rare bigram "${term}" must be dropped`).toBeNull();
        continue;
      }
      expect(got, `term "${term}"`).not.toBeNull();
      if (got === null) continue;
      expect(got.df).toBe(docs.size);
      if (docs.size > (LEX.pruneThresholdDf as number)) {
        prunedTerms++;
        expect(got.docs.size).toBe(LEX.pruneKeep);
      } else {
        expect([...got.docs.keys()].sort((a, b) => a - b)).toEqual(
          [...docs.keys()].sort((a, b) => a - b),
        );
      }
      for (const [d, p] of got.docs) {
        expect(p.impact).toBeGreaterThanOrEqual(1);
        expect(p.impact).toBeLessThanOrEqual(255);
        expect(p.title, `title bit of "${term}" in ${d}`).toBe(docs.get(d));
      }
      if (got.tail) withTail++;
      checked++;
    }
    expect(checked).toBe(out.manifest.lexical.n_terms);
    expect(prunedTerms).toBeGreaterThan(0);
    expect(withTail).toBeGreaterThan(0);
    expect(out.manifest.lexical.n_packs).toBeGreaterThan(1);
  });

  it("pruning keeps the highest impacts, unchanged", () => {
    const full = buildIndex(fixtureCorpus(), {
      ...OPTS,
      lexical: { ...LEX, pruneThresholdDf: 1e9 },
    });
    const ref = reference(input.docs);
    const big = [...ref].filter(([, d]) => d.size > (LEX.pruneThresholdDf as number));
    expect(big.length).toBeGreaterThan(0);
    for (const [term] of big) {
      const kept = postings(term)?.docs ?? new Map();
      const all = postings(term, full)?.docs ?? new Map();
      let minKept = 256;
      for (const [d, p] of kept) {
        expect(all.get(d)).toEqual(p); // same impact as in the unpruned list
        minKept = Math.min(minKept, p.impact);
      }
      for (const [d, p] of all) if (!kept.has(d)) expect(p.impact).toBeLessThanOrEqual(minKept);
    }
  });

  it("impacts follow BM25F: a title hit outscores the same term only in the abstract", () => {
    const got = postings("cach");
    expect(got).not.toBeNull();
    const t = [...(got?.docs.values() ?? [])].filter((p) => p.title).map((p) => p.impact);
    const a = [...(got?.docs.values() ?? [])].filter((p) => !p.title).map((p) => p.impact);
    if (t.length > 0 && a.length > 0) {
      expect(t.reduce((x, y) => x + y) / t.length).toBeGreaterThan(
        a.reduce((x, y) => x + y) / a.length,
      );
    }
  });

  it("fielded author and venue terms are indexed", () => {
    expect(postings("a:smith")?.df).toBeGreaterThan(0);
    expect(postings("v:neurips")?.df).toBe(input.docs.filter((d) => d.venue === "NeurIPS").length);
  });
});

describe("stores", () => {
  it("cards and doc records match the input, block by block", () => {
    for (let b = 0; b * BLOCK_DOCS < input.docs.length; b++) {
      const cards = new CardBlockReader(file(paths.card(3, b)), { verify: true });
      const recs = new DocBlockReader(file(paths.doc(3, b)), { verify: true });
      for (let i = 0; i < cards.count; i++) {
        const d = input.docs[b * BLOCK_DOCS + i];
        if (d === undefined) throw new Error("count");
        const c = cards.card(i);
        expect(c.key).toBe(paperKey(d));
        expect(c.key).not.toBe("");
        expect(c.title).toBe(d.title);
        expect(c.nAuthors).toBe(d.authors.length);
        expect(c.authors).toEqual(d.authors.slice(0, 3));
        expect(c.snippet.length).toBeLessThanOrEqual(301);
        expect(c.snippet).toBe(cutAtWord(d.abstract, 300));
        expect(c.year).toBe(d.year);
        expect(c.cites).toBe(d.citedBy);
        expect(Boolean(c.flags & CardFlag.retracted)).toBe(d.docId === 13);
        const r = recs.doc(i);
        expect(r.abstract).toBe(d.abstract);
        expect(r.authors.map((a) => a.name)).toEqual(d.authors.slice(0, 10));
        expect(r.nAuthors).toBe(d.authors.length);
        expect([r.doi, r.arxivId, r.pubDate, r.openalexId]).toEqual([
          d.doi,
          d.arxivId,
          d.pubDate,
          d.openalexId,
        ]);
      }
      expect(cards.count).toBe(Math.min(BLOCK_DOCS, input.docs.length - b * BLOCK_DOCS));
    }
  });

  it("feature records match", () => {
    const fieldOf = out.manifest.features.subfield_fields;
    const f = new CoreFeatures(file(paths.featureCore(3)), fieldOf, { verify: true });
    const impact = new ImpactFeatures(file(paths.featureImpact(3)), { verify: true });
    expect([f.count, impact.count]).toEqual([input.docs.length, input.docs.length]);
    for (const { docId: i, ...d } of input.docs) {
      expect([f.year(i), f.field(i), f.subfield(i), f.flags(i), f.citesLog(i)]).toEqual([
        d.year,
        d.field,
        d.subfield,
        d.flags,
        d.citesLog,
      ]);
      expect([impact.velocity(i), impact.citerankP(i)]).toEqual([d.velocity, d.citerankP]);
    }
  });

  it("graph: out/in lists are the deduplicated edges without self-citations", () => {
    const outs = new Map<number, Set<number>>();
    for (let i = 0; i < input.edges.src.length; i++) {
      const s = input.edges.src[i] as number;
      const d = input.edges.dst[i] as number;
      if (s !== d) outs.set(s, (outs.get(s) ?? new Set()).add(d));
    }
    for (const doc of input.docs) {
      const g = new GraphBlockReader(file(paths.graph(3, doc.docId >> 9)), { verify: true });
      const i = doc.docId & (BLOCK_DOCS - 1);
      expect([...g.out(i)]).toEqual([...(outs.get(doc.docId) ?? [])].sort((a, b) => a - b));
      const inn = g.in(i);
      const citers = [...outs].filter(([, d]) => d.has(doc.docId)).map(([s]) => s);
      expect([...inn.docs]).toEqual(citers.sort((a, b) => a - b));
      expect([...inn.scores]).toEqual([...inn.docs].map((s) => input.docs[s]?.citerankP));
    }
    expect(out.report.graphEdges).toBe([...outs.values()].reduce((s, d) => s + d.size, 0));
  });

  it("graph: similar papers are stored per paper, best first, with their components", () => {
    const sim = input.arrays.sim;
    if (sim === undefined) throw new Error("fixture has no similar papers");
    const want = new Map<number, { doc: number; score: number; components: number }[]>();
    for (let e = 0; e < sim.src.length; e++) {
      const s = sim.src[e] as number;
      const list = want.get(s) ?? [];
      list.push({
        doc: sim.dst[e] as number,
        score: sim.score[e] as number,
        components: sim.comp[e] as number,
      });
      want.set(s, list);
    }
    for (const doc of input.docs) {
      const g = new GraphBlockReader(file(paths.graph(3, doc.docId >> 9)), { verify: true });
      const exp = (want.get(doc.docId) ?? []).sort((a, b) => b.score - a.score || a.doc - b.doc);
      expect(g.sim(doc.docId & (BLOCK_DOCS - 1))).toEqual(exp);
    }
    expect(out.report.similarPairs).toBe(sim.src.length);
  });

  it("id maps resolve DOIs (any case, with prefix), arXiv ids (any version) and OpenAlex ids", () => {
    const look = (key: bigint): number =>
      new IdMapReader(file(paths.idmap(3, idBucket(key))), { verify: true }).lookup(key);
    for (const d of input.docs) {
      if (d.doi) expect(look(idKey.doi(`https://doi.org/${d.doi.toUpperCase()}`))).toBe(d.docId);
      if (d.arxivId)
        expect(look(idKey.arxiv(`arXiv:${d.arxivId.replace(/v\d+$/, "")}v9`))).toBe(d.docId);
      if (d.openalexId) expect(look(idKey.openalex(`W${d.openalexId}`))).toBe(d.docId);
      expect(look(idKey.s2(d.s2CorpusId))).toBe(d.docId);
      // The card's key always resolves back to the paper.
      expect(look(parsePaperKey(paperKey(d)) ?? 0n)).toBe(d.docId);
    }
    expect(look(idKey.doi("10.9999/not-here"))).toBe(-1);
    expect(out.files.filter((f) => f.path.includes("/idmap/"))).toHaveLength(256 + 1);
    // The recent-ids file holds exactly the arXiv papers of the build month and the 3 before.
    const recent = new IdMapReader(file(paths.recentArxiv(3)), { verify: true });
    let expected = 0;
    for (const d of input.docs) {
      if (!d.arxivId) continue;
      const isRecent = (arxivMonth(d.arxivId) ?? 0) >= 2026 * 12 + 11 - 3;
      const hit = recent.lookup(idKey.arxiv(d.arxivId));
      expect(hit >= 0).toBe(isRecent);
      if (isRecent) expected++;
    }
    expect(expected).toBeGreaterThan(0);
    expect(recent.count).toBeLessThanOrEqual(expected);
  });

  it("suggest: every titled paper is in its prefix partition, heaviest first", () => {
    const index = JSON.parse(new TextDecoder().decode(file("idx/v3/suggest/index.json"))) as {
      prefixes: string[];
    };
    const seen = new Set<number>();
    for (const p of index.prefixes) {
      const list = readSuggest(file(paths.suggest(3, p)), { verify: true });
      for (let i = 0; i < list.length; i++) {
        const s = list[i];
        if (s === undefined) continue;
        expect(suggestPrefix(s.label)).toBe(p);
        if (i > 0) expect(s.weight).toBeLessThanOrEqual(list[i - 1]?.weight ?? 0);
        seen.add(s.ref);
      }
    }
    expect(seen.size).toBe(input.docs.length);
  });

  it("vector files slice the cluster-major arrays exactly", () => {
    const c = readCentroids(file(paths.centroids(3)), { verify: true });
    expect([...c.firstDoc]).toEqual([...input.arrays.firstDoc]);
    for (let k = 0; k < c.k; k++) {
      const lo = c.firstDoc[k] as number;
      const r = new ClusterReader(file(paths.cluster(3, k)), { verify: true });
      expect(r.n).toBe((c.firstDoc[k + 1] as number) - lo);
      const codeBytes = new Uint8Array(r.codes.buffer, r.codes.byteOffset, r.codes.byteLength);
      expect([...codeBytes]).toEqual([
        ...input.arrays.codes.subarray(lo * CODE_BYTES, (lo + r.n) * CODE_BYTES),
      ]);
    }
  });
});

describe("manifest and gates", () => {
  it("writes a valid manifest that describes the build", () => {
    const m = out.manifest;
    expect(m.tokenizer_version).toBe(TOKENIZER_VERSION);
    expect(m.corpus.n_docs).toBe(600);
    expect(m.files.count).toBe(out.files.length + 1);
    expect(m.files.sha256_tree).toBe(sha256Tree(out.files));
    expect(m.blocks.n_blocks).toBe(2);
    expect(m.lexical.n_tail_files).toBe(out.files.filter((f) => f.path.includes("/lex/t")).length);
  });

  it("is deterministic: the same input gives byte-identical files", () => {
    const again = buildIndex(fixtureCorpus(), OPTS);
    expect(again.files.map((f) => f.path)).toEqual(out.files.map((f) => f.path));
    expect(again.manifest).toEqual(out.manifest);
  });

  it("fails when ANN 10@100 is under 0.8", () => {
    const low = fixtureCorpus();
    expect(() =>
      buildIndex(
        { ...low, meta: { ...low.meta, ann: { at_10_in_100: 0.7, at_100_in_100: 0.5 } } },
        { ...OPTS, skipAnnGate: false },
      ),
    ).toThrow(/10@100 0.7 < 0.8/);
  });

  it("fails when a LitSearch gold paper is missing, reporting every problem", () => {
    let err: unknown;
    try {
      buildIndex(fixtureCorpus(), {
        ...OPTS,
        evalQueries: [{ qid: 0, gold_doc_ids: [1, 9999], missing_corpusids: [42] }],
      });
    } catch (e) {
      err = e;
    }
    expect(err).toBeInstanceOf(GateError);
    expect((err as GateError).failures).toHaveLength(2);
  });

  it("fails when a paper has no public key", () => {
    const c = fixtureCorpus();
    const docs = c.docs.map((d, i) =>
      i === 4 ? { ...d, openalexId: 0, arxivId: "", doi: "", s2CorpusId: 0 } : d,
    );
    expect(() => buildIndex({ ...c, docs }, OPTS)).toThrow(/1 papers have no OpenAlex/);
  });

  it("rejects vector arrays that do not cover the corpus", () => {
    const bad = fixtureCorpus();
    const firstDoc = Uint32Array.from(bad.arrays.firstDoc);
    firstDoc[firstDoc.length - 1] = 599;
    expect(() => buildIndex({ ...bad, arrays: { ...bad.arrays, firstDoc } }, OPTS)).toThrow(
      /first_doc/,
    );
  });

  it("shuffled ties do not change the output (citation order)", () => {
    const base = fixtureCorpus();
    const r = rng(1);
    const idx = Array.from(base.edges.src, (_, i) => i).sort(() => r() - 0.5);
    const shuffled = {
      ...base,
      edges: {
        src: Uint32Array.from(idx, (i) => base.edges.src[i] as number),
        dst: Uint32Array.from(idx, (i) => base.edges.dst[i] as number),
      },
    };
    expect(buildIndex(shuffled, OPTS).manifest.files.sha256_tree).toBe(
      out.manifest.files.sha256_tree,
    );
  });
});
