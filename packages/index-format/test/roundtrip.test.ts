import { termHash } from "@rpde/codecs";
import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  BLOCK_DOCS,
  type Card,
  CardBlockReader,
  ClusterReader,
  CoreFeatures,
  clusterFileBytes,
  clusterOf,
  DocBlockReader,
  type DocRecord,
  decodePostingList,
  FeatureWriter,
  FormatError,
  GraphBlockReader,
  type GraphNode,
  IdMapReader,
  ImpactFeatures,
  idBucket,
  idKey,
  NO_TAIL,
  PackReader,
  type Posting,
  PostingCursor,
  parseManifest,
  quantizeLogCount,
  readCentroids,
  readModel,
  readSuggest,
  splitPostings,
  TailFileReader,
  TailFileWriter,
  writeCardBlock,
  writeCentroids,
  writeCluster,
  writeDocBlock,
  writeGraphBlock,
  writeIdMap,
  writeModel,
  writePack,
  writeSuggest,
} from "../src/index.js";
import { sampleFiles, sampleManifest } from "./samples.js";

const text = fc.string({ unit: "grapheme", maxLength: 80 });
const u8 = fc.integer({ min: 0, max: 255 });
const verify = { verify: true } as const;

const cardArb: fc.Arbitrary<Card> = fc
  .record({
    key: fc.oneof(
      fc.constant(""),
      fc.nat().map((n) => `oa:W${n + 1}`),
      fc.string({ maxLength: 40 }),
    ),
    title: text,
    authors: fc.array(text, { maxLength: 3 }),
    extra: fc.nat(500),
    venueShort: text,
    year: fc.integer({ min: 0, max: 2100 }),
    cites: fc.nat(1_000_000),
    flags: fc.integer({ min: 0, max: 7 }),
    snippet: fc.string({ unit: "grapheme", maxLength: 300 }),
  })
  .map(({ extra, ...c }) => ({ ...c, nAuthors: c.authors.length + extra }));

const docArb: fc.Arbitrary<DocRecord> = fc
  .record({
    openalexId: fc.maxSafeNat(),
    title: text,
    abstract: fc.string({ unit: "grapheme", maxLength: 2000 }),
    authors: fc.array(
      fc.record({ entityId: fc.integer({ min: 0, max: 0xffffffff }), name: text }),
      { maxLength: 10 },
    ),
    extra: fc.nat(3000),
    venueName: text,
    doi: text,
    arxivId: text,
    oaUrl: text,
    pubDate: fc.constantFrom("", "2024-02-29", "1999-12-31"),
    nRefsExternal: fc.nat(5000),
  })
  .map(({ extra, ...d }) => ({ ...d, nAuthors: d.authors.length + extra }));

/** A field per subfield, and documents in those subfields. */
const featuresArb = fc.array(u8, { minLength: 1, maxLength: 40 }).chain((fields) =>
  fc.record({
    fields: fc.constant(fields),
    docs: fc.array(
      fc.record({
        year: fc.oneof(fc.constant(0), fc.integer({ min: 1901, max: 2155 })),
        subfield: fc.nat(fields.length - 1),
        flags: fc.integer({ min: 0, max: 31 }),
        citesLog: u8,
        velocity: u8,
        citerankP: u8,
      }),
      { maxLength: 300 },
    ),
  }),
);

const postingsArb: fc.Arbitrary<Posting[]> = fc
  .uniqueArray(fc.nat(2_000_000), { minLength: 1, maxLength: 3000 })
  .chain((docs) =>
    fc.tuple(
      fc.constant(docs),
      fc.array(fc.integer({ min: 1, max: 255 }), {
        minLength: docs.length,
        maxLength: docs.length,
      }),
      fc.array(fc.boolean(), { minLength: docs.length, maxLength: docs.length }),
    ),
  )
  .map(([docs, impacts, titles]) =>
    docs.map((doc, i) => ({ doc, impact: impacts[i] as number, title: titles[i] as boolean })),
  );

/** All postings of a list, as a set of "doc:impact:title" strings. */
function flatten(list: Uint8Array): string[] {
  const out: string[] = [];
  for (const s of decodePostingList(list)) {
    for (let i = 0; i < s.docIds.length; i++) {
      out.push(`${s.docIds[i]}:${s.impact}:${s.title[i] ? 1 : 0}`);
    }
  }
  return out;
}

describe("card and doc blocks", () => {
  it("round-trip any records", () => {
    fc.assert(
      fc.property(fc.array(cardArb, { maxLength: 40 }), (cards) => {
        const r = new CardBlockReader(writeCardBlock(cards), verify);
        expect(r.count).toBe(cards.length);
        cards.forEach((c, i) => {
          expect(r.card(i)).toEqual({
            ...c,
            key: c.key.normalize("NFC"),
            title: c.title.normalize("NFC"),
            authors: c.authors.map((a) => a.normalize("NFC")),
            venueShort: c.venueShort.normalize("NFC"),
            snippet: c.snippet.normalize("NFC"),
          });
        });
      }),
      { numRuns: 60 },
    );
    fc.assert(
      fc.property(fc.array(docArb, { maxLength: 20 }), (docs) => {
        const r = new DocBlockReader(writeDocBlock(docs), verify);
        docs.forEach((d, i) => {
          const got = r.doc(i);
          expect(got.openalexId).toBe(d.openalexId);
          expect(got.abstract).toBe(d.abstract.normalize("NFC"));
          expect(got.authors.map((a) => a.entityId)).toEqual(d.authors.map((a) => a.entityId));
          expect(got.nAuthors).toBe(d.nAuthors);
          expect(got.pubDate).toBe(d.pubDate);
          expect(got.nRefsExternal).toBe(d.nRefsExternal);
        });
      }),
      { numRuns: 40 },
    );
  });

  it("rejects blocks over 512 records and bad records", () => {
    const c: Card = {
      key: "oa:W1",
      title: "t",
      nAuthors: 0,
      authors: [],
      venueShort: "",
      year: 2020,
      cites: 0,
      flags: 0,
      snippet: "",
    };
    expect(() => writeCardBlock(Array(BLOCK_DOCS + 1).fill(c))).toThrow(RangeError);
    expect(() => writeCardBlock([{ ...c, authors: ["a", "b", "c", "d"], nAuthors: 4 }])).toThrow(
      RangeError,
    );
    const r = new CardBlockReader(writeCardBlock([c]));
    expect(() => r.card(1)).toThrow(FormatError);
  });
});

describe("paper features", () => {
  it("round-trip column by column, the field through the subfield", () => {
    fc.assert(
      fc.property(featuresArb, ({ fields, docs }) => {
        const w = new FeatureWriter(docs.length);
        docs.forEach((d, i) => {
          w.set(i, { ...d, field: fields[d.subfield] as number });
        });
        const core = new CoreFeatures(w.writeCore(), w.subfieldFields(fields.length), verify);
        const impact = new ImpactFeatures(w.writeImpact(), verify);
        expect([core.count, impact.count]).toEqual([docs.length, docs.length]);
        docs.forEach((d, i) => {
          expect({
            year: core.year(i),
            subfield: core.subfield(i),
            flags: core.flags(i),
            citesLog: core.citesLog(i),
            velocity: impact.velocity(i),
            citerankP: impact.citerankP(i),
          }).toEqual(d);
          expect(core.field(i)).toBe(fields[d.subfield]);
        });
        expect(() => core.year(docs.length)).toThrow(RangeError);
        expect(() => core.flags(-1)).toThrow(RangeError);
      }),
      { numRuns: 50 },
    );
  });

  it("refuses values that do not fit", () => {
    const ok = {
      year: 2020,
      field: 1,
      subfield: 0,
      flags: 0,
      citesLog: 0,
      velocity: 0,
      citerankP: 0,
    };
    const w = new FeatureWriter(2);
    w.set(0, ok);
    expect(() => w.set(2, ok)).toThrow(/document 2/);
    expect(() => w.set(1, { ...ok, field: 2 })).toThrow(/subfield 0 is in field 1/);
    expect(() => w.set(1, { ...ok, subfield: 256 })).toThrow(/subfield/);
    expect(() => w.set(1, { ...ok, year: 1900 })).toThrow(/year 1900/);
    expect(() => w.set(1, { ...ok, citesLog: 1.5 })).toThrow(/citesLog/);
    w.set(1, { ...ok, subfield: 3, field: 4 });
    expect(w.subfieldFields(5)).toEqual([1, 0, 0, 4, 0]);
    expect(() => w.subfieldFields(3)).toThrow(/more than 3/);
  });

  it("quantises counts like the spec", () => {
    expect(quantizeLogCount(0)).toBe(0);
    expect(quantizeLogCount(1)).toBe(16);
    expect(quantizeLogCount(1e30)).toBe(255);
  });
});

describe("postings", () => {
  it("split into head + tail without losing, duplicating or reordering postings", () => {
    fc.assert(
      fc.property(postingsArb, fc.constantFrom(64, 512, 8192), (postings, cap) => {
        const split = splitPostings(postings, cap);
        expect(split.head.length).toBeLessThanOrEqual(cap);
        const all = [...flatten(split.head), ...(split.tail ? flatten(split.tail) : [])];
        const want = postings.map((p) => `${p.doc}:${p.impact}:${p.title ? 1 : 0}`);
        expect([...all].sort()).toEqual([...want].sort());
        const impacts = all.map((s) => Number(s.split(":")[1]));
        expect(impacts).toEqual([...impacts].sort((a, b) => b - a)); // non-increasing overall
        expect(split.maxImpact).toBe(Math.max(...postings.map((p) => p.impact)));
        if (split.tail) expect(split.tailMaxImpact).toBe(impacts[flatten(split.head).length]);
      }),
      { numRuns: 80 },
    );
  });

  it("stream through a cursor with a reused buffer", () => {
    const postings = Array.from({ length: 1000 }, (_, i) => ({
      doc: i * 7,
      impact: 1 + (i % 5),
      title: i % 3 === 0,
    }));
    const { head } = splitPostings(postings, 1 << 20);
    const c = new PostingCursor(head, new Uint32Array(4));
    let n = 0;
    let last = 256;
    while (c.next()) {
      expect(c.impact).toBeLessThan(last);
      last = c.impact;
      for (let i = 0; i < c.count; i++) {
        expect((c.docs[i] as number) % 7).toBe(0);
        expect(c.inTitle(i)).toBe(((c.docs[i] as number) / 7) % 3 === 0);
      }
      n += c.count;
    }
    expect(n).toBe(1000);
  });
});

describe("packs and tails", () => {
  it("find every term and its head/tail, and miss absent terms", () => {
    const tails = new TailFileWriter();
    const terms = Array.from({ length: 300 }, (_, t) => {
      const postings = Array.from({ length: 1 + ((t * 37) % 900) }, (_, i) => ({
        doc: i * 3 + t,
        impact: 1 + ((i * 13 + t) % 200),
        title: (i + t) % 4 === 0,
      }));
      return { term: `term${t}`, postings, split: splitPostings(postings, 512) };
    });
    const packTerms = terms.map(({ term, postings, split }) => ({
      hash: termHash(term),
      df: postings.length,
      maxImpact: split.maxImpact,
      head: split.head,
      ...(split.tail
        ? { tail: { file: 3, ...tails.add(split.tail), maxImpact: split.tailMaxImpact } }
        : {}),
    }));
    const pack = new PackReader(writePack(packTerms), verify);
    const tailFile = new TailFileReader(tails.finish(), verify);
    expect(pack.nTerms).toBe(300);
    for (const { term, postings, split } of terms) {
      const e = pack.find(termHash(term));
      expect(e).not.toBeNull();
      if (e === null) continue;
      expect(e.df).toBe(postings.length);
      expect(pack.head(e)).toEqual(split.head);
      if (split.tail) {
        expect(e.tailFile).toBe(3);
        expect(tailFile.list(e.tailOff, e.tailLen)).toEqual(split.tail);
      } else {
        expect(e.tailFile).toBe(NO_TAIL);
      }
    }
    for (let i = 0; i < 200; i++) expect(pack.find(termHash(`absent${i}`))).toBeNull();
  });

  it("fails the build on a hash collision", () => {
    const head = splitPostings([{ doc: 1, impact: 9, title: false }], 64).head;
    const t = { hash: 42n, df: 1, maxImpact: 9, head };
    expect(() => writePack([t, t])).toThrow(/collision/);
  });

  it("binary-searches correctly over the full 64-bit range", () => {
    fc.assert(
      fc.property(
        fc.uniqueArray(fc.bigInt({ min: 0n, max: 2n ** 64n - 1n }), {
          minLength: 1,
          maxLength: 200,
        }),
        fc.bigInt({ min: 0n, max: 2n ** 64n - 1n }),
        (hashes, probe) => {
          const head = splitPostings([{ doc: 0, impact: 1, title: false }], 64).head;
          const pack = new PackReader(
            writePack(hashes.map((hash) => ({ hash, df: 1, maxImpact: 1, head }))),
          );
          for (const h of hashes) expect(pack.find(h)).not.toBeNull();
          expect(pack.find(probe) !== null).toBe(hashes.includes(probe));
        },
      ),
    );
  });
});

describe("vectors", () => {
  it("round-trip the centroids (int8 values exact, scales within f16 precision)", () => {
    const dim = 16;
    const k = 5;
    const c = Int8Array.from({ length: k * dim }, (_, i) => (i % 255) - 127);
    const cs = readCentroids(
      writeCentroids({
        k,
        dim,
        scale: Float32Array.from([0.5, 0.25, 1, 2, 0.125]),
        c,
        firstDoc: Uint32Array.from([0, 10, 10, 25, 40, 41]),
      }),
      verify,
    );
    expect(cs.dim).toBe(dim);
    expect(cs.c).toEqual(c);
    expect([...cs.firstDoc]).toEqual([0, 10, 10, 25, 40, 41]);
    expect([...cs.scale]).toEqual([0.5, 0.25, 1, 2, 0.125]);
    expect(clusterOf(cs.firstDoc, 0)).toBe(0);
    expect(clusterOf(cs.firstDoc, 10)).toBe(2); // cluster 1 is empty
    expect(clusterOf(cs.firstDoc, 40)).toBe(4);
    expect(clusterOf(cs.firstDoc, 41)).toBe(-1);
  });

  it("serves cluster codes as an aligned view, sized as clusterFileBytes says", () => {
    const n = 7;
    const codes = Uint8Array.from({ length: n * 128 }, (_, i) => (i * 31) & 0xff);
    const file = writeCluster(codes);
    expect(file.length).toBe(clusterFileBytes(n));
    const r = new ClusterReader(file, verify);
    expect(r.n).toBe(n);
    expect(new Uint8Array(r.codes.buffer, r.codes.byteOffset, r.codes.byteLength)).toEqual(codes);
    expect(r.codeBytes(3)).toEqual(codes.subarray(3 * 128, 4 * 128));
    expect(() => r.codeBytes(n)).toThrow();
    expect(() => writeCluster(new Uint8Array(100))).toThrow(RangeError);
    // misaligned input still works (copy path)
    const shifted = new Uint8Array(file.length + 1);
    shifted.set(file, 1);
    const r2 = new ClusterReader(shifted.subarray(1));
    expect(r2.codes).toEqual(r.codes);
  });
});

describe("graph blocks", () => {
  it("round-trip out, in and sim edges", () => {
    const nodeArb: fc.Arbitrary<GraphNode> = fc.record({
      out: fc
        .uniqueArray(fc.nat(5_000_000), { maxLength: 300 })
        .map((a) => a.sort((x, y) => x - y)),
      in: fc.uniqueArray(fc.record({ doc: fc.nat(5_000_000), score: u8 }), {
        selector: (e) => e.doc,
        maxLength: 300,
      }),
      sim: fc.array(fc.record({ doc: fc.nat(5_000_000), score: u8, components: u8 }), {
        maxLength: 20,
      }),
    });
    fc.assert(
      fc.property(fc.array(nodeArb, { maxLength: 30 }), (nodes) => {
        const g = new GraphBlockReader(writeGraphBlock(nodes), verify);
        nodes.forEach((n, i) => {
          expect([...g.out(i)]).toEqual(n.out);
          const sortedIn = [...n.in].sort((a, b) => a.doc - b.doc);
          const got = g.in(i);
          expect([...got.docs]).toEqual(sortedIn.map((e) => e.doc));
          expect([...got.scores]).toEqual(sortedIn.map((e) => e.score));
          expect(g.sim(i)).toEqual(n.sim);
        });
      }),
      { numRuns: 40 },
    );
  });
});

describe("id map", () => {
  it("normalises external ids", () => {
    expect(idKey.doi("https://doi.org/10.1145/ABC")).toBe(idKey.doi("10.1145/abc"));
    expect(idKey.doi("doi:10.1/X")).toBe(idKey.doi("10.1/x"));
    expect(idKey.arxiv("arXiv:2401.01234v3")).toBe(idKey.arxiv("2401.01234"));
    expect(idKey.openalex("W2741809807")).toBe(idKey.openalex(2741809807));
    expect(idKey.openalex("https://openalex.org/W42")).toBe(idKey.openalex(42));
    expect(() => idKey.openalex("nope")).toThrow(RangeError);
  });

  it("looks up every key and misses absent ones", () => {
    const entries = Array.from({ length: 500 }, (_, i) => ({
      key: idKey.openalex(i + 1),
      doc: i * 2,
    }));
    const r = new IdMapReader(writeIdMap(entries), verify);
    for (const e of entries) expect(r.lookup(e.key)).toBe(e.doc);
    expect(r.lookup(idKey.openalex(100_000))).toBe(-1);
    expect(idBucket(0xab00000000000000n)).toBe(0xab);
  });
});

describe("suggest", () => {
  it("round-trips sorted by weight", () => {
    const entries = [
      { label: "graph neural networks", kind: 2, ref: 7, weight: 10 },
      { label: "graph", kind: 0, ref: 1, weight: 900 },
      { label: "Grace Hopper", kind: 1, ref: 3, weight: 50 },
    ] as const;
    const got = readSuggest(writeSuggest(entries), verify);
    expect(got.map((s) => s.weight)).toEqual([900, 50, 10]);
    expect(got[1]).toEqual(entries[2]);
  });
});

describe("manifest", () => {
  it("accepts the sample and rejects unknown keys or wrong versions", () => {
    expect(parseManifest(sampleManifest()).index_version).toBe(1);
    expect(() => parseManifest({ ...sampleManifest(), surprise: 1 })).toThrow();
    expect(() => parseManifest({ ...sampleManifest(), format_version: 3 })).toThrow();
  });
});

describe("suggestPrefix", () => {
  it("folds accents and case, keeps ASCII letters and digits", async () => {
    const { suggestPrefix } = await import("../src/index.js");
    expect(suggestPrefix("Attention Is All You Need")).toBe("at");
    expect(suggestPrefix("Économie")).toBe("ec");
    expect(suggestPrefix("3D Gaussian")).toBe("3d");
    expect(suggestPrefix("α-helix")).toBe("__");
    expect(suggestPrefix("A")).toBe("a_");
    expect(suggestPrefix("")).toBe("__");
    expect(suggestPrefix("  x y")).toBe("xy");
  });
  it("always returns two characters from [a-z0-9_]", async () => {
    const { suggestPrefix } = await import("../src/index.js");
    fc.assert(fc.property(fc.string(), (s) => /^[a-z0-9_]{2}$/.test(suggestPrefix(s))));
  });
});

describe("paper keys", () => {
  it("picks OpenAlex, then arXiv, then DOI, then S2", async () => {
    const { paperKey } = await import("../src/index.js");
    const none = { openalexId: 0, arxivId: "", doi: "", s2CorpusId: 0 };
    expect(paperKey({ ...none, openalexId: 7, arxivId: "1706.03762" })).toBe("oa:W7");
    expect(paperKey({ ...none, arxivId: "arXiv:1706.03762v5", doi: "10.1/x" })).toBe(
      "arxiv:1706.03762",
    );
    expect(paperKey({ ...none, doi: "https://doi.org/10.18653/V1/N19-1423" })).toBe(
      "doi:10.18653/v1/n19-1423",
    );
    expect(paperKey({ ...none, s2CorpusId: 52967399 })).toBe("s2:52967399");
    expect(paperKey(none)).toBe("");
  });

  it("parses every key paperKey writes, and the forms people paste", async () => {
    const { idKey, paperKey, parsePaperKey } = await import("../src/index.js");
    fc.assert(
      fc.property(
        fc.record({
          openalexId: fc.oneof(fc.constant(0), fc.integer({ min: 1, max: 2 ** 40 })),
          arxivId: fc.constantFrom("", "1706.03762", "2401.01234v2", "hep-th/9901001"),
          doi: fc.constantFrom("", "10.1145/3292500.3330701", "10.48550/arXiv.1706.03762"),
          s2CorpusId: fc.oneof(fc.constant(0), fc.integer({ min: 1, max: 2 ** 32 })),
        }),
        (ids) => {
          const key = paperKey(ids);
          if (key === "") return;
          const expected = ids.openalexId
            ? idKey.openalex(ids.openalexId)
            : ids.arxivId
              ? idKey.arxiv(ids.arxivId)
              : ids.doi
                ? idKey.doi(ids.doi)
                : idKey.s2(ids.s2CorpusId);
          expect(parsePaperKey(key)).toBe(expected);
        },
      ),
    );
    expect(parsePaperKey("W2741809807")).toBe(idKey.openalex(2741809807));
    expect(parsePaperKey("https://openalex.org/W2741809807")).toBe(idKey.openalex(2741809807));
    expect(parsePaperKey("10.48550/arXiv.1706.03762")).toBe(idKey.doi("10.48550/arxiv.1706.03762"));
    expect(parsePaperKey("https://doi.org/10.1145/ABC")).toBe(idKey.doi("10.1145/abc"));
    for (const bad of [
      "",
      "W0",
      "oa:",
      "s2:x",
      "1706.03762",
      "doi:11.1/x",
      "arxiv:not-an-id!",
      "arxiv:1706",
      "x".repeat(300),
    ]) {
      expect(parsePaperKey(bad), bad).toBeNull();
    }
  });

  it("never throws on any input", async () => {
    const { parsePaperKey } = await import("../src/index.js");
    fc.assert(fc.property(fc.string({ maxLength: 300 }), (s) => void parsePaperKey(s)));
  });
});

describe("ltr model", () => {
  it("round-trips a forest exactly, including float64 thresholds", () => {
    const model = readModel(sampleFiles().model as Uint8Array, { verify: true });
    expect(model.meta).toEqual({ modelVersion: "sample-1", features: ["a", "b"], asOfYear: 2026 });
    expect([...model.forest.threshold]).toEqual([0.5, 2.25, 0, 0, 0, 0]);
    expect([...model.forest.roots]).toEqual([0, 5]);
    expect([...model.forest.missing]).toEqual([2, 1, 0, 0, 0, 0]);
    const t = 0.1 + 0.2; // not representable in float32
    const f = { ...model.forest, threshold: Float64Array.from([t, 2.25, 0, 0, 0, 0]) };
    const again = readModel(writeModel({ meta: model.meta, forest: f }));
    expect(again.forest.threshold[0]).toBe(t);
  });

  it("refuses inconsistent forests and bad structure", () => {
    const { meta, forest } = readModel(sampleFiles().model as Uint8Array);
    expect(() => writeModel({ meta, forest: { ...forest, value: new Float64Array(2) } })).toThrow();
    expect(() => writeModel({ meta: { ...meta, features: ["a"] }, forest })).toThrow();
    const loop = { ...forest, left: Int32Array.from([0, 2, -1, -1, -1, -1]) };
    expect(() => readModel(writeModel({ meta, forest: loop }))).toThrow(FormatError);
  });
});
