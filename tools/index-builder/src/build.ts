/**
 * Builds the whole format v2 index in memory and checks the build gates (plan step 1.5,
 * doc 04). `main.ts` loads the pipeline output and writes the result; tests call
 * `buildIndex` directly on a fixture corpus.
 */
import { createHash } from "node:crypto";
import {
  BLOCK_DOCS,
  FEATURE_CHUNK_DOCS,
  FEATURE_RECORD_BYTES,
  FORMAT_VERSION,
  MAX_FILE_BYTES,
  MAX_FILES,
  type Manifest,
  openFile,
  paperKey,
  parseManifest,
  paths,
  readCentroids,
  readHeader,
} from "@rpde/index-format";
import { TOKENIZER_VERSION } from "@rpde/tokenizer";
import { buildLexical, DEFAULT_LEXICAL, type LexicalParams, type LexicalStats } from "./lexical.js";
import type { SampleInput } from "./load.js";
import { buildModel, type LtrInput, type ModelBuild } from "./model.js";
import {
  buildCardsAndDocs,
  buildFeatures,
  buildGraph,
  buildIdMaps,
  buildSuggest,
  type IdMapStats,
  type OutFile,
} from "./stores.js";
import { buildVectors } from "./vectors.js";

/** ANN 10@100 the pipeline must reach before an index is published (doc 04 §8, ADR-027). */
export const MIN_ANN_10_IN_100 = 0.8;
export const CODE_BITS = 1024;

export interface EvalQuery {
  readonly qid: number;
  readonly gold_doc_ids: readonly number[];
  readonly missing_corpusids: readonly number[];
}

export interface BuildOptions {
  readonly indexVersion: number;
  /** ISO timestamp; fixed by the caller so rebuilds of the same input are byte-identical. */
  readonly builtAt: string;
  readonly gitSha: string;
  readonly snapshot: string;
  readonly lexical?: Partial<LexicalParams>;
  /** LitSearch queries: every gold paper must be in the index. */
  readonly evalQueries?: readonly EvalQuery[];
  /** Tests build tiny corpora whose IVF cannot be meaningful; never set it for real builds. */
  readonly skipAnnGate?: boolean;
  /** The learned ranker; without it the manifest has no `ltr` and serving uses RRF order. */
  readonly ltr?: LtrInput;
}

export interface BuildReport {
  readonly lexical: LexicalStats;
  readonly graphEdges: number;
  /** Similar-paper pairs stored in the SIM sections. */
  readonly similarPairs: number;
  /** The learned ranker's parity check, when a model was shipped. */
  readonly ltr: {
    readonly modelVersion: string;
    readonly trees: number;
    readonly parityRows: number;
    readonly parityMaxDelta: number;
  } | null;
  readonly idmap: IdMapStats;
  readonly files: number;
  readonly bytes: number;
  readonly largestFile: { readonly path: string; readonly bytes: number };
  readonly bytesByDir: Readonly<Record<string, number>>;
}

export interface BuildResult {
  readonly files: readonly OutFile[];
  readonly manifest: Manifest;
  readonly report: BuildReport;
}

export class GateError extends Error {
  constructor(readonly failures: readonly string[]) {
    super(`build gates failed:\n  - ${failures.join("\n  - ")}`);
    this.name = "GateError";
  }
}

const sha256 = (b: Uint8Array | string): string => createHash("sha256").update(b).digest("hex");

/** Hash of the sorted `(path, sha256)` list: one value that changes if any file changes. */
export function sha256Tree(files: readonly OutFile[]): string {
  const lines = [...files]
    .sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0))
    .map((f) => `${f.path}\0${sha256(f.bytes)}\n`);
  return sha256(lines.join(""));
}

export function buildIndex(input: SampleInput, opts: BuildOptions): BuildResult {
  const v = opts.indexVersion;
  const { docs, meta } = input;
  const params: LexicalParams = { ...DEFAULT_LEXICAL, ...opts.lexical };

  const lex = buildLexical(docs, params);
  const files: OutFile[] = [];
  for (const [i, bytes] of lex.packs.entries()) files.push({ path: paths.pack(v, i), bytes });
  for (const [i, bytes] of lex.tails.entries()) files.push({ path: paths.tail(v, i), bytes });
  files.push(...buildVectors(v, input.arrays, meta));
  files.push(...buildFeatures(v, docs));
  files.push(...buildCardsAndDocs(v, docs));
  const graph = buildGraph(v, docs, input.edges, input.arrays.sim);
  files.push(...graph.files);
  const idmap = buildIdMaps(v, docs);
  files.push(...idmap.files);
  files.push(...buildSuggest(v, docs));
  let model: ModelBuild | null = null;
  const modelFailures: string[] = [];
  if (opts.ltr !== undefined) {
    try {
      model = buildModel(v, opts.ltr);
      files.push(model.file);
    } catch (e) {
      modelFailures.push((e as Error).message);
    }
  }

  const failures = [...modelFailures, ...checkGates(files, input, opts)];
  if (failures.length > 0) throw new GateError(failures);

  const bytes = files.reduce((s, f) => s + f.bytes.length, 0);
  const manifest = parseManifest({
    index_version: v,
    format_version: FORMAT_VERSION,
    tokenizer_version: TOKENIZER_VERSION,
    built_at: opts.builtAt,
    git_sha: opts.gitSha,
    corpus: { n_docs: docs.length, snapshot: opts.snapshot, delta_watermark: opts.builtAt },
    lexical: {
      avgdl_title: lex.stats.avgdlTitle,
      avgdl_abstract: lex.stats.avgdlAbstract,
      k1: params.k1,
      b: params.b,
      field_weights: { title: params.wTitle, abstract: params.wAbstract },
      impact_scale: lex.stats.impactScale,
      n_terms: lex.stats.nTerms,
      n_packs: lex.stats.nPacks,
      n_tail_files: lex.stats.nTailFiles,
      head_cap_bytes: params.headCapBytes,
      prune_threshold_df: params.pruneThresholdDf,
      prune_keep: params.pruneKeep,
      bigram_min_df: params.bigramMinDf,
    },
    vector: {
      model: meta.model,
      dim: meta.dim,
      query_instruction: meta.query_instruction,
      k: meta.k,
      code_bits: CODE_BITS,
      nprobe_default: meta.nprobe_default,
      nprobe_max: meta.nprobe_max,
      ann_10_in_100: meta.ann.at_10_in_100,
      ann_100_in_100: meta.ann.at_100_in_100,
    },
    features: {
      chunk_docs: FEATURE_CHUNK_DOCS,
      record_bytes: FEATURE_RECORD_BYTES,
      n_chunks: Math.ceil(docs.length / FEATURE_CHUNK_DOCS),
      fields: meta.fields,
      subfields: meta.subfields,
    },
    blocks: { block_docs: BLOCK_DOCS, n_blocks: Math.ceil(docs.length / BLOCK_DOCS) },
    ...(model === null ? {} : { ltr: model.manifest }),
    // The manifest itself is counted, but not hashed (it holds the hash).
    files: { count: files.length + 1, bytes, sha256_tree: sha256Tree(files) },
  });

  const largest = files.reduce((m, f) => (f.bytes.length > m.bytes.length ? f : m));
  const bytesByDir: Record<string, number> = {};
  for (const f of files) {
    const dir = f.path.split("/")[2] ?? "";
    bytesByDir[dir] = (bytesByDir[dir] ?? 0) + f.bytes.length;
  }
  return {
    files,
    manifest,
    report: {
      lexical: lex.stats,
      graphEdges: graph.nEdges,
      similarPairs: graph.nSim,
      ltr:
        model === null
          ? null
          : {
              modelVersion: model.manifest.model_version,
              trees: model.manifest.n_trees,
              parityRows: model.parity.rows,
              parityMaxDelta: model.parity.maxDelta,
            },
      idmap: idmap.stats,
      files: files.length + 1,
      bytes,
      largestFile: { path: largest.path, bytes: largest.bytes.length },
      bytesByDir,
    },
  };
}

/** Every gate is checked, so one failing build reports all of its problems at once. */
function checkGates(files: readonly OutFile[], input: SampleInput, opts: BuildOptions): string[] {
  const fail: string[] = [];
  const { docs, meta } = input;

  if (files.length + 1 > MAX_FILES) fail.push(`${files.length + 1} files > ${MAX_FILES}`);
  const seen = new Set<string>();
  for (const f of files) {
    if (seen.has(f.path)) fail.push(`duplicate path ${f.path}`);
    seen.add(f.path);
    if (f.bytes.length > MAX_FILE_BYTES) fail.push(`${f.path}: ${f.bytes.length} B > 20 MiB`);
    if (!f.path.endsWith(".bin")) continue;
    // Checksums: re-open every binary file exactly as a browser would (verify on).
    try {
      openFile(f.bytes, readHeader(f.bytes).kind, { verify: true });
    } catch (e) {
      fail.push(`${f.path}: ${(e as Error).message}`);
    }
  }

  const v = opts.indexVersion;
  const get = (p: string): Uint8Array | undefined => files.find((f) => f.path === p)?.bytes;
  const cents = get(paths.centroids(v));
  if (meta.dim !== CODE_BITS)
    fail.push(`vector dim ${meta.dim} != ${CODE_BITS} (one code bit per dim)`);
  if (cents === undefined) fail.push("missing centroids.bin");
  else {
    const c = readCentroids(cents, { verify: true });
    if (c.dim !== meta.dim || c.k !== meta.k) fail.push("centroid shape != meta");
    if (c.firstDoc[c.k] !== docs.length) fail.push("centroids do not cover every doc");
  }

  if (meta.n_docs !== docs.length) fail.push("meta.n_docs != docs");
  const keyless = docs.filter((d) => paperKey(d) === "").length;
  if (keyless > 0) fail.push(`${keyless} papers have no OpenAlex, arXiv, DOI or S2 id`);
  if (!opts.skipAnnGate && !(meta.ann.at_10_in_100 >= MIN_ANN_10_IN_100)) {
    fail.push(`ANN 10@100 ${meta.ann.at_10_in_100} < ${MIN_ANN_10_IN_100}`);
  }
  if (opts.evalQueries !== undefined) {
    let missing = 0;
    let outOfRange = 0;
    for (const q of opts.evalQueries) {
      missing += q.missing_corpusids.length;
      for (const d of q.gold_doc_ids) if (d < 0 || d >= docs.length) outOfRange++;
    }
    if (missing > 0) fail.push(`${missing} LitSearch gold papers are not in the corpus`);
    if (outOfRange > 0) fail.push(`${outOfRange} gold doc ids are out of range`);
  }
  return fail;
}
