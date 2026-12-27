/**
 * Reads the pipeline hand-off (pipeline/src/rpde_pipeline/export.py) into typed structures.
 * Everything is in doc-id order already (cluster-major, doc 04 §2.2). Documents stream one
 * Parquet row group at a time; the arrays are held as typed arrays.
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import {
  asyncBufferFromFile,
  type FileMetaData,
  parquetMetadataAsync,
  parquetRead,
  parquetReadObjects,
} from "hyparquet";

export interface SampleDoc {
  readonly docId: number;
  readonly source: string;
  readonly openalexId: number;
  readonly s2CorpusId: number;
  readonly title: string;
  readonly abstract: string;
  readonly authors: readonly string[];
  readonly venue: string;
  readonly doi: string;
  readonly arxivId: string;
  readonly oaUrl: string;
  readonly pubDate: string;
  readonly citedBy: number;
  readonly nRefsExternal: number;
  // feature record (doc 04 §6), already quantised by the pipeline
  readonly year: number;
  readonly field: number;
  readonly subfield: number;
  readonly flags: number;
  readonly citesLog: number;
  readonly velocity: number;
  readonly citerankP: number;
  readonly pagerankP: number;
  readonly citePctlAge: number;
  readonly venuePrior: number;
}

/** Similar-paper lists (doc 04 §9 SIM), sorted by source doc, best first. */
export interface SimLists {
  readonly src: Uint32Array;
  readonly dst: Uint32Array;
  readonly score: Uint8Array;
  readonly comp: Uint8Array;
}

export interface SampleArrays {
  readonly centroidsQ: Int8Array;
  readonly centroidsScale: Float32Array;
  readonly firstDoc: Uint32Array;
  readonly codes: Uint8Array;
  /** Absent in exports made before similar papers existed. */
  readonly sim?: SimLists;
}

export interface SampleMeta {
  readonly n_docs: number;
  readonly k: number;
  readonly dim: number;
  /** Workers AI id of the embedding model (the pipeline's EmbedderSpec.workers_ai). */
  readonly model: string;
  readonly query_instruction: string | null;
  readonly nprobe_default: number;
  readonly nprobe_max: number;
  /** ANN quality measured by the pipeline (vectors.ann_quality). */
  readonly ann: { readonly at_10_in_100: number; readonly at_100_in_100: number };
  readonly fields: string[];
  readonly subfields: string[];
  readonly litsearch_gold_missing: number;
}

export interface SampleInput {
  readonly docs: readonly SampleDoc[];
  /** In-corpus citations: `src[i]` cites `dst[i]`, sorted by (src, dst). */
  readonly edges: { readonly src: Uint32Array; readonly dst: Uint32Array };
  readonly arrays: SampleArrays;
  readonly meta: SampleMeta;
}

const num = (v: unknown): number => (typeof v === "bigint" ? Number(v) : Number(v ?? 0));
const str = (v: unknown): string => (typeof v === "string" ? v : "");

async function readArray<T>(
  dir: string,
  spec: Record<string, { dtype: string; shape: number[]; file: string }>,
  name: string,
  Ctor: new (buf: ArrayBuffer) => T,
  dtype: string,
): Promise<T> {
  const s = spec[name];
  if (s === undefined) throw new Error(`arrays.json has no ${name}`);
  if (s.dtype !== dtype) throw new Error(`${name}: dtype ${s.dtype}, expected ${dtype}`);
  const bytes = await readFile(join(dir, s.file));
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Ctor(copy.buffer);
}

/** The hand-off opened for streaming: everything but the documents is loaded. */
export interface CorpusExport {
  readonly meta: SampleMeta;
  readonly edges: SampleInput["edges"];
  readonly arrays: SampleArrays;
  docs(): AsyncGenerator<SampleDoc>;
}

function toDoc(r: Record<string, unknown>): SampleDoc {
  return {
    docId: num(r.doc_id),
    source: str(r.source),
    openalexId: num(r.openalex_id),
    s2CorpusId: num(r.s2_corpus_id),
    title: str(r.title),
    abstract: str(r.abstract),
    authors: Array.isArray(r.authors) ? r.authors.map(str) : [],
    venue: str(r.venue),
    doi: str(r.doi),
    arxivId: str(r.arxiv_id),
    oaUrl: str(r.oa_url),
    pubDate: str(r.pub_date),
    citedBy: num(r.cited_by),
    nRefsExternal: num(r.n_refs_external),
    year: num(r.year),
    field: num(r.field),
    subfield: num(r.subfield),
    flags: num(r.flags),
    citesLog: num(r.cites_log),
    velocity: num(r.velocity),
    citerankP: num(r.citerank_p),
    pagerankP: num(r.pagerank_p),
    citePctlAge: num(r.cite_pctl_age),
    venuePrior: num(r.venue_prior),
  };
}

const DOC_COLUMNS = [
  "doc_id",
  "source",
  "openalex_id",
  "s2_corpus_id",
  "title",
  "abstract",
  "authors",
  "venue",
  "doi",
  "arxiv_id",
  "oa_url",
  "pub_date",
  "cited_by",
  "n_refs_external",
  "year",
  "field",
  "subfield",
  "flags",
  "cites_log",
  "velocity",
  "citerank_p",
  "pagerank_p",
  "cite_pctl_age",
  "venue_prior",
];

/** Row ranges of a file's row groups, in order. */
function* rowGroups(metadata: FileMetaData): Generator<{ rowStart: number; rowEnd: number }> {
  let rowStart = 0;
  for (const g of metadata.row_groups) {
    const rowEnd = rowStart + Number(g.num_rows);
    yield { rowStart, rowEnd };
    rowStart = rowEnd;
  }
}

async function* readDocs(path: string): AsyncGenerator<SampleDoc> {
  const file = await asyncBufferFromFile(path);
  const metadata = await parquetMetadataAsync(file);
  let next = 0;
  for (const range of rowGroups(metadata)) {
    const rows = await parquetReadObjects({ file, metadata, columns: DOC_COLUMNS, ...range });
    for (const r of rows) {
      const d = toDoc(r);
      if (d.docId !== next) throw new Error(`docs.parquet is not in doc-id order at row ${next}`);
      next++;
      yield d;
    }
  }
}

async function readEdges(path: string): Promise<SampleInput["edges"]> {
  const file = await asyncBufferFromFile(path);
  const metadata = await parquetMetadataAsync(file);
  const n = Number(metadata.num_rows);
  const read = async (column: string): Promise<Uint32Array> => {
    const out = new Uint32Array(n);
    let filled = 0;
    for (const range of rowGroups(metadata)) {
      await parquetRead({
        file,
        metadata,
        columns: [column],
        ...range,
        onChunk: ({ columnData, rowStart }) => {
          for (let i = 0; i < columnData.length; i++) out[rowStart + i] = num(columnData[i]);
          filled += columnData.length;
        },
      });
    }
    if (filled !== n) throw new Error(`${path}: read ${filled} of ${n} ${column} values`);
    return out;
  };
  return { src: await read("src_doc"), dst: await read("dst_doc") };
}

export async function openCorpus(dir: string): Promise<CorpusExport> {
  const spec = JSON.parse(await readFile(join(dir, "arrays.json"), "utf8"));
  const arrays: SampleArrays = {
    centroidsQ: await readArray(dir, spec, "centroids_q", Int8Array, "int8"),
    centroidsScale: await readArray(dir, spec, "centroids_scale", Float32Array, "float32"),
    firstDoc: await readArray(dir, spec, "first_doc", Uint32Array, "uint32"),
    codes: await readArray(dir, spec, "codes", Uint8Array, "uint8"),
    ...("sim_src" in spec
      ? {
          sim: {
            src: await readArray(dir, spec, "sim_src", Uint32Array, "uint32"),
            dst: await readArray(dir, spec, "sim_dst", Uint32Array, "uint32"),
            score: await readArray(dir, spec, "sim_score", Uint8Array, "uint8"),
            comp: await readArray(dir, spec, "sim_comp", Uint8Array, "uint8"),
          },
        }
      : {}),
  };
  return {
    meta: JSON.parse(await readFile(join(dir, "meta.json"), "utf8")) as SampleMeta,
    edges: await readEdges(join(dir, "graph.parquet")),
    arrays,
    docs: () => readDocs(join(dir, "docs.parquet")),
  };
}

/** The whole hand-off in memory: the evaluation on the sample, not the 1M corpus. */
export async function loadSample(dir: string): Promise<SampleInput> {
  const { meta, edges, arrays, docs: stream } = await openCorpus(dir);
  const docs: SampleDoc[] = [];
  for await (const d of stream()) docs.push(d);
  if (meta.n_docs !== docs.length) throw new Error("meta.n_docs does not match docs.parquet");
  return { docs, edges, arrays, meta };
}
