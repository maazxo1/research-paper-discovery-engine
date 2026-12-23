import { termHash } from "@rpde/codecs";
import {
  idKey,
  splitPostings,
  TailFileWriter,
  writeCardBlock,
  writeCentroids,
  writeCluster,
  writeDocBlock,
  writeFeatureChunk,
  writeGraphBlock,
  writeIdMap,
  writePack,
  writeProjection,
  writeSuggest,
} from "../src/index.js";

/** A valid manifest for a tiny index. */
export function sampleManifest() {
  return {
    index_version: 1,
    format_version: 2,
    tokenizer_version: "rpde-en-1+snowball-english-2026",
    built_at: "2026-12-23T00:00:00Z",
    git_sha: "0000000",
    corpus: { n_docs: 3, snapshot: "fixture", delta_watermark: "2026-12-23T00:00:00Z" },
    lexical: {
      avgdl_title: 9.8,
      avgdl_abstract: 171.3,
      k1: 1.2,
      b: 0.75,
      field_weights: { title: 3, abstract: 1 },
      impact_scale: 0.0371,
      n_terms: 2,
      n_packs: 1,
      n_tail_files: 1,
      head_cap_bytes: 8192,
      prune_threshold_df: 20000,
      prune_keep: 20000,
      bigram_min_df: 10,
    },
    vector: {
      model: "@cf/baai/bge-m3",
      dim: 4,
      proj_dim: 2,
      k: 2,
      code_bits: 1024,
      nprobe_default: 8,
      recall_at_100: 0.95,
    },
    features: {
      chunk_docs: 32768,
      record_bytes: 12,
      n_chunks: 1,
      fields: ["cs"],
      subfields: ["ml"],
    },
    blocks: { block_docs: 512, n_blocks: 1 },
    files: { count: 12, bytes: 4096, sha256_tree: "" },
  };
}

/**
 * One small, deterministic, valid file of every kind. The golden test pins their exact bytes;
 * the fuzz test corrupts them.
 */
export function sampleFiles(): Record<string, Uint8Array> {
  const card = {
    key: "oa:W3099700870",
    title: "Dense Passage Retrieval for Open-Domain Question Answering",
    nAuthors: 8,
    authors: ["Vladimir Karpukhin", "Barlas Oğuz", "Sewon Min"],
    venueShort: "EMNLP",
    year: 2020,
    cites: 3121,
    flags: 1,
    snippet: "Open-domain question answering relies on efficient passage retrieval…",
  };
  const postings = Array.from({ length: 40 }, (_, i) => ({
    doc: i * 5,
    impact: 200 - (i % 6) * 30,
    title: i % 4 === 0,
  }));
  const split = splitPostings(postings, 64);
  const tails = new TailFileWriter();
  const tail =
    split.tail === null
      ? undefined
      : { file: 0, ...tails.add(split.tail), maxImpact: split.tailMaxImpact };
  const small = splitPostings([{ doc: 3, impact: 17, title: true }], 64);
  return {
    card: writeCardBlock([
      card,
      { ...card, title: "Ünïcödé — test", authors: [], nAuthors: 0, flags: 6 },
    ]),
    doc: writeDocBlock([
      {
        openalexId: 3099700870,
        title: card.title,
        abstract:
          "We show that retrieval can be practically implemented using dense representations alone.",
        authors: [{ entityId: 7, name: "Vladimir Karpukhin" }],
        nAuthors: 8,
        venueName: "Empirical Methods in Natural Language Processing",
        doi: "10.18653/v1/2020.emnlp-main.550",
        arxivId: "2004.04906",
        oaUrl: "https://aclanthology.org/2020.emnlp-main.550.pdf",
        pubDate: "2020-11-16",
        nRefsExternal: 12,
      },
    ]),
    feature: writeFeatureChunk([
      {
        year: 2020,
        field: 17,
        subfield: 1702,
        flags: 5,
        citesLog: 186,
        velocity: 150,
        citerankP: 250,
        pagerankP: 240,
        citePctlAge: 254,
        venuePrior: 200,
      },
      {
        year: 0,
        field: 0,
        subfield: 0,
        flags: 0,
        citesLog: 0,
        velocity: 0,
        citerankP: 0,
        pagerankP: 0,
        citePctlAge: 0,
        venuePrior: 0,
      },
    ]),
    pack: writePack([
      {
        hash: termHash("retriev"),
        df: postings.length,
        maxImpact: split.maxImpact,
        head: split.head,
        ...(tail ? { tail } : {}),
      },
      { hash: termHash("dens passag"), df: 1, maxImpact: small.maxImpact, head: small.head },
    ]),
    tail: tails.finish(),
    proj: writeProjection({
      dim: 4,
      projDim: 2,
      mean: Float32Array.from([0.1, -0.2, 0.3, 0]),
      w: Float32Array.from([1, 0, 0, 1, 0.5, 0.5, -1, 0.25]),
    }),
    centroids: writeCentroids({
      k: 2,
      projDim: 2,
      scale: Float32Array.from([0.01, 0.02]),
      c: Int8Array.from([127, -127, 5, 9]),
      firstDoc: Uint32Array.from([0, 2, 3]),
    }),
    cluster: writeCluster({
      projDim: 2,
      codes: Uint8Array.from({ length: 256 }, (_, i) => i),
      v: Int8Array.from([1, -1, 100, -100]),
      scale: [0.5, 0.25],
    }),
    graph: writeGraphBlock([
      {
        out: [1, 2, 900],
        in: [{ doc: 5, score: 200 }],
        sim: [{ doc: 2, score: 230, components: 0b011011 }],
      },
      { out: [], in: [], sim: [] },
    ]),
    idmap: writeIdMap([
      { key: idKey.doi("10.18653/v1/2020.emnlp-main.550"), doc: 0 },
      { key: idKey.arxiv("2004.04906"), doc: 0 },
      { key: idKey.openalex("W3099700870"), doc: 0 },
    ]),
    suggest: writeSuggest([
      { label: "dense passage retrieval", kind: 0, ref: 0, weight: 3121 },
      { label: "Karpukhin", kind: 1, ref: 7, weight: 40 },
    ]),
  };
}
