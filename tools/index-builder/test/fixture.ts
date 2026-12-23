/**
 * A deterministic 600-paper fixture corpus in the pipeline hand-off shape (`SampleInput`).
 * Text comes from 200 real arXiv abstracts (CC0, the tokenizer's fixture), each used three
 * times with a varied title, so terms have realistic distributions and some high df.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { CODE_BYTES, FeatureFlag } from "@rpde/index-format";
import type { SampleDoc, SampleInput } from "../src/load.js";

const ARXIV = join(import.meta.dirname, "../../../packages/tokenizer/test/fixtures/arxiv-200.json");

/** mulberry32: small, seeded, reproducible. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const SURNAMES = ["Smith", "García", "Zhang", "Müller", "O'Brien", "Kumar", "Nakamura", "Ivanova"];
const VENUES = [
  "NeurIPS",
  "Proceedings of ACL 2024",
  "arXiv",
  "IEEE Transactions on Pattern Analysis and Machine Intelligence",
  "",
];
const PREFIX = ["", "Revisiting ", "On "];

export interface FixtureOptions {
  readonly n?: number;
  readonly k?: number;
  readonly dim?: number;
  readonly projDim?: number;
  readonly seed?: number;
}

export function fixtureCorpus(o: FixtureOptions = {}): SampleInput {
  const n = o.n ?? 600;
  const k = o.k ?? 5;
  const dim = o.dim ?? 16;
  const projDim = o.projDim ?? 8;
  const rand = rng(o.seed ?? 7);
  const papers = (
    JSON.parse(readFileSync(ARXIV, "utf8")) as {
      papers: { id: string; title: string; abstract: string }[];
    }
  ).papers;

  const docs: SampleDoc[] = [];
  for (let i = 0; i < n; i++) {
    const p = papers[i % papers.length] as { id: string; title: string; abstract: string };
    const copy = Math.floor(i / papers.length);
    const nAuthors = 1 + (i % 14); // exercises the 3-name card and 10-name doc caps
    const authors = Array.from(
      { length: nAuthors },
      (_, a) => `${["Ana", "Bo", "Chen"][a % 3]} ${SURNAMES[(i + a) % SURNAMES.length]}`,
    );
    const year = 2015 + (i % 11);
    docs.push({
      docId: i,
      source: i % 2 === 0 ? "litsearch" : "openalex",
      openalexId: i % 9 === 0 ? 0 : 4_000_000_000 + i,
      s2CorpusId: 1000 + i,
      title: `${PREFIX[copy % PREFIX.length]}${p.title}`,
      abstract: i % 50 === 49 ? "" : p.abstract,
      authors,
      venue: VENUES[i % VENUES.length] as string,
      doi: i % 3 === 0 ? `10.1234/Fixture.${i}` : "",
      arxivId: copy === 0 ? p.id : "",
      oaUrl: i % 4 === 0 ? `https://example.org/${i}.pdf` : "",
      pubDate: i % 5 === 0 ? "" : `${year}-0${1 + (i % 9)}-1${i % 10}`,
      citedBy: Math.floor(rand() * 5000),
      nRefsExternal: Math.floor(rand() * 80),
      year,
      field: 1 + (i % 3),
      subfield: 100 + (i % 7),
      flags:
        (i % 2 ? FeatureFlag.openAccess : 0) |
        (i % 7 === 0 ? FeatureFlag.preprint : 0) |
        (i % 50 === 49 ? 0 : FeatureFlag.hasAbstract) |
        (i === 13 ? FeatureFlag.retracted : 0),
      citesLog: Math.floor(rand() * 256),
      velocity: Math.floor(rand() * 256),
      citerankP: Math.floor(rand() * 256),
      pagerankP: Math.floor(rand() * 256),
      citePctlAge: Math.floor(rand() * 256),
      venuePrior: Math.floor(rand() * 256),
    });
  }

  // Citations: each paper cites up to 6 random others (self-citations and repeats included,
  // so the builder's filtering is exercised); sorted by (src, dst) like graph.parquet.
  const pairs: [number, number][] = [];
  for (let s = 0; s < n; s++) {
    for (let j = 0, m = Math.floor(rand() * 7); j < m; j++) pairs.push([s, Math.floor(rand() * n)]);
  }
  pairs.push([5, 5], [5, 6], [5, 6]);
  pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);

  const firstDoc = new Uint32Array(k + 1);
  for (let c = 0; c <= k; c++) firstDoc[c] = Math.round((c * n) / k);
  const i8 = (len: number): Int8Array =>
    Int8Array.from({ length: len }, () => Math.floor(rand() * 255) - 127);
  const f32 = (len: number): Float32Array => Float32Array.from({ length: len }, () => rand() - 0.5);
  return {
    docs,
    edges: { src: Uint32Array.from(pairs, (p) => p[0]), dst: Uint32Array.from(pairs, (p) => p[1]) },
    arrays: {
      projMean: f32(dim),
      projW: f32(dim * projDim),
      centroidsQ: i8(k * projDim),
      centroidsScale: Float32Array.from({ length: k }, () => 0.001 + rand() * 0.01),
      firstDoc,
      codes: Uint8Array.from({ length: n * CODE_BYTES }, () => Math.floor(rand() * 256)),
      vQ: i8(n * projDim),
      vScale: Float32Array.from({ length: n }, () => 0.001 + rand() * 0.01),
    },
    meta: {
      n_docs: n,
      k,
      dim,
      proj_dim: projDim,
      model: "fixture",
      recall_at_100: 0.95,
      fields: ["", "Computer Science", "Mathematics", "Physics"],
      subfields: [],
      litsearch_gold_missing: 0,
    },
  };
}
