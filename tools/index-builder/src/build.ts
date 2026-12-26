/**
 * Builds the format v2 index (doc 04) and checks the build gates (doc 05 §7).
 *
 * `IndexBuilder` streams: documents are added in doc-id order, files go to the sink as they
 * are completed, and only per-document numbers stay in memory, so the 1M corpus builds in a
 * few GB (the weekly merge runs on a 16 GB machine). `main.ts` runs it on disk; `buildIndex`
 * is the same builder in memory, for tests and fixtures.
 */
import {
  BLOCK_DOCS,
  FEATURE_CHUNK_DOCS,
  FEATURE_RECORD_BYTES,
  FORMAT_VERSION,
  type Manifest,
  paperKey,
  parseManifest,
  paths,
  readCentroids,
} from "@rpde/index-format";
import { CITATION_PRIOR } from "@rpde/ranking";
import { TOKENIZER_VERSION } from "@rpde/tokenizer";
import { DEFAULT_LEXICAL, type LexicalParams, type LexicalStats } from "./lexical.js";
import { LexicalBuilder, type LexicalBuildOptions } from "./lexical-build.js";
import type { SampleArrays, SampleDoc, SampleInput, SampleMeta } from "./load.js";
import { buildModel, type LtrInput, type ModelBuild } from "./model.js";
import { ReadBack } from "./readback.js";
import { CheckedSink, type FileSink, MemorySink, type OutFile } from "./sink.js";
import { MemorySpill, type Spill } from "./spill.js";
import {
  buildGraph,
  DocStoreBuilder,
  FeatureBuilder,
  IdMapBuilder,
  type IdMapStats,
  PriorBuilder,
  SuggestBuilder,
} from "./stores.js";
import { buildVectors } from "./vectors.js";

export { type OutFile, sha256Tree } from "./sink.js";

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
  /** Working-set knobs; they never change the output. */
  readonly working?: LexicalBuildOptions;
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

export interface IndexSummary {
  readonly manifest: Manifest;
  readonly report: BuildReport;
}

export class GateError extends Error {
  constructor(readonly failures: readonly string[]) {
    super(`build gates failed:\n  - ${failures.join("\n  - ")}`);
    this.name = "GateError";
  }
}

/** The inputs that are not documents: small enough to hold, needed once all documents are in. */
export interface CorpusArrays {
  /** In-corpus citations: `src[i]` cites `dst[i]`. */
  readonly edges: { readonly src: Uint32Array; readonly dst: Uint32Array };
  readonly arrays: SampleArrays;
}

export class IndexBuilder {
  private readonly out: CheckedSink;
  private readonly params: LexicalParams;
  private readonly lexical: LexicalBuilder;
  private readonly docStore: DocStoreBuilder;
  private readonly features: FeatureBuilder;
  private readonly prior: PriorBuilder;
  private readonly ids: IdMapBuilder;
  private readonly suggest: SuggestBuilder;
  private readonly readBack: ReadBack;
  private readonly citerankP: Uint8Array;
  private nDocs = 0;
  private keyless = 0;

  constructor(
    private readonly meta: SampleMeta,
    private readonly opts: BuildOptions,
    sink: FileSink,
    spill: Spill,
  ) {
    const v = opts.indexVersion;
    this.out = new CheckedSink(sink);
    this.params = { ...DEFAULT_LEXICAL, ...opts.lexical };
    this.lexical = new LexicalBuilder(this.params, spill, opts.working);
    this.docStore = new DocStoreBuilder(v, this.out);
    this.features = new FeatureBuilder(v, this.out);
    this.prior = new PriorBuilder(v, meta.n_docs, CITATION_PRIOR.signal, this.out);
    this.ids = new IdMapBuilder(v, this.out, opts.builtAt);
    this.suggest = new SuggestBuilder(v, this.out);
    this.readBack = new ReadBack(meta.n_docs);
    this.citerankP = new Uint8Array(meta.n_docs);
  }

  /** Adds the next document; they must come in doc-id order from 0. */
  add(d: SampleDoc): void {
    if (d.docId !== this.nDocs) {
      throw new Error(`document ${d.docId} is out of order (expected ${this.nDocs})`);
    }
    if (this.nDocs >= this.meta.n_docs) throw new Error(`more documents than meta.n_docs`);
    this.citerankP[this.nDocs++] = d.citerankP;
    if (paperKey(d) === "") this.keyless++;
    this.lexical.add(d);
    this.docStore.add(d);
    this.features.add(d);
    this.prior.add(d);
    this.ids.add(d);
    this.suggest.add(d);
    this.readBack.add(d);
  }

  /** Writes everything that needs the whole corpus, checks the gates, returns the manifest. */
  finish({ edges, arrays }: CorpusArrays): IndexSummary {
    const { meta, opts, out, params, nDocs } = this;
    const v = opts.indexVersion;
    if (nDocs !== meta.n_docs) throw new Error(`${nDocs} documents, meta.n_docs ${meta.n_docs}`);

    this.docStore.finish();
    this.features.finish();
    this.prior.finish();
    const idmap = this.ids.finish();
    this.suggest.finish();
    buildVectors(v, arrays, meta, out);
    const graph = buildGraph(v, this.citerankP, edges, arrays.sim, out);
    const lex = this.lexical.finish({
      tail: (i, bytes) => out.write({ path: paths.tail(v, i), bytes }),
      pack: (i, bytes) => out.write({ path: paths.pack(v, i), bytes }),
    });
    const failures: string[] = [];
    let model: ModelBuild | null = null;
    if (opts.ltr !== undefined) {
      try {
        model = buildModel(v, opts.ltr);
        out.write(model.file);
      } catch (e) {
        failures.push((e as Error).message);
      }
    }

    failures.push(
      ...out.gate(1),
      ...this.corpusGates(readCentroids(out.read(paths.centroids(v)), { verify: true })),
      ...this.readBack.check(v, lex.nPacks, params, out),
    );
    if (failures.length > 0) throw new GateError(failures);

    const manifest = parseManifest({
      index_version: v,
      format_version: FORMAT_VERSION,
      tokenizer_version: TOKENIZER_VERSION,
      built_at: opts.builtAt,
      git_sha: opts.gitSha,
      corpus: { n_docs: nDocs, snapshot: opts.snapshot, delta_watermark: opts.builtAt },
      lexical: {
        avgdl_title: lex.avgdlTitle,
        avgdl_abstract: lex.avgdlAbstract,
        k1: params.k1,
        b: params.b,
        field_weights: { title: params.wTitle, abstract: params.wAbstract },
        impact_scale: lex.impactScale,
        n_terms: lex.nTerms,
        n_packs: lex.nPacks,
        n_tail_files: lex.nTailFiles,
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
        n_chunks: Math.ceil(nDocs / FEATURE_CHUNK_DOCS),
        fields: meta.fields,
        subfields: meta.subfields,
      },
      blocks: { block_docs: BLOCK_DOCS, n_blocks: Math.ceil(nDocs / BLOCK_DOCS) },
      ...(model === null ? {} : { ltr: model.manifest }),
      prior: { ...CITATION_PRIOR },
      // The manifest itself is counted, but not hashed (it holds the hash).
      files: { count: out.count + 1, bytes: out.bytes, sha256_tree: out.sha256Tree },
    });
    return {
      manifest,
      report: {
        lexical: lex,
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
        idmap,
        files: out.count + 1,
        bytes: out.bytes,
        largestFile: out.largest,
        bytesByDir: out.bytesByDir,
      },
    };
  }

  /** Every gate is checked, so one failing build reports all of its problems at once. */
  private corpusGates(centroids: { dim: number; k: number; firstDoc: Uint32Array }): string[] {
    const { meta, opts, nDocs } = this;
    const fail: string[] = [];
    if (meta.dim !== CODE_BITS) {
      fail.push(`vector dim ${meta.dim} != ${CODE_BITS} (one code bit per dim)`);
    }
    if (centroids.dim !== meta.dim || centroids.k !== meta.k) fail.push("centroid shape != meta");
    if (centroids.firstDoc[centroids.k] !== nDocs) fail.push("centroids do not cover every doc");
    if (this.keyless > 0) {
      fail.push(`${this.keyless} papers have no OpenAlex, arXiv, DOI or S2 id`);
    }
    if (!opts.skipAnnGate && !(meta.ann.at_10_in_100 >= MIN_ANN_10_IN_100)) {
      fail.push(`ANN 10@100 ${meta.ann.at_10_in_100} < ${MIN_ANN_10_IN_100}`);
    }
    if (opts.evalQueries !== undefined) {
      let missing = 0;
      let outOfRange = 0;
      for (const q of opts.evalQueries) {
        missing += q.missing_corpusids.length;
        for (const d of q.gold_doc_ids) if (d < 0 || d >= nDocs) outOfRange++;
      }
      if (missing > 0) fail.push(`${missing} LitSearch gold papers are not in the corpus`);
      if (outOfRange > 0) fail.push(`${outOfRange} gold doc ids are out of range`);
    }
    return fail;
  }
}

export interface BuildResult extends IndexSummary {
  readonly files: readonly OutFile[];
}

/** Builds a small corpus entirely in memory. */
export function buildIndex(input: SampleInput, opts: BuildOptions): BuildResult {
  const sink = new MemorySink();
  const builder = new IndexBuilder(input.meta, opts, sink, new MemorySpill());
  for (const d of input.docs) builder.add(d);
  return { files: sink.files, ...builder.finish(input) };
}
