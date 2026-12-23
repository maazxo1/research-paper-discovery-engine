/**
 * Reads the pipeline hand-off (pipeline/src/rpde_pipeline/export.py) into typed structures.
 * Everything is in doc-id order already (cluster-major, doc 04 §2.2).
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { asyncBufferFromFile, parquetReadObjects } from "hyparquet";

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

export interface SampleArrays {
  readonly projMean: Float32Array;
  readonly projW: Float32Array;
  readonly centroidsQ: Int8Array;
  readonly centroidsScale: Float32Array;
  readonly firstDoc: Uint32Array;
  readonly codes: Uint8Array;
  readonly vQ: Int8Array;
  readonly vScale: Float32Array;
}

export interface SampleMeta {
  readonly n_docs: number;
  readonly k: number;
  readonly dim: number;
  readonly proj_dim: number;
  readonly model: string;
  readonly recall_at_100: number;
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

export async function loadSample(dir: string): Promise<SampleInput> {
  const rows = (await parquetReadObjects({
    file: await asyncBufferFromFile(join(dir, "docs.parquet")),
  })) as Record<string, unknown>[];
  const docs: SampleDoc[] = rows.map((r, i) => {
    const docId = num(r.doc_id);
    if (docId !== i) throw new Error(`docs.parquet is not in doc-id order at row ${i}`);
    return {
      docId,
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
  });
  const g = (await parquetReadObjects({
    file: await asyncBufferFromFile(join(dir, "graph.parquet")),
  })) as { src_doc: unknown; dst_doc: unknown }[];
  const edges = {
    src: Uint32Array.from(g, (e) => num(e.src_doc)),
    dst: Uint32Array.from(g, (e) => num(e.dst_doc)),
  };
  const spec = JSON.parse(await readFile(join(dir, "arrays.json"), "utf8"));
  const arrays: SampleArrays = {
    projMean: await readArray(dir, spec, "proj_mean", Float32Array, "float32"),
    projW: await readArray(dir, spec, "proj_w", Float32Array, "float32"),
    centroidsQ: await readArray(dir, spec, "centroids_q", Int8Array, "int8"),
    centroidsScale: await readArray(dir, spec, "centroids_scale", Float32Array, "float32"),
    firstDoc: await readArray(dir, spec, "first_doc", Uint32Array, "uint32"),
    codes: await readArray(dir, spec, "codes", Uint8Array, "uint8"),
    vQ: await readArray(dir, spec, "v_q", Int8Array, "int8"),
    vScale: await readArray(dir, spec, "v_scale", Float32Array, "float32"),
  };
  const meta = JSON.parse(await readFile(join(dir, "meta.json"), "utf8")) as SampleMeta;
  if (meta.n_docs !== docs.length) throw new Error("meta.n_docs does not match docs.parquet");
  return { docs, edges, arrays, meta };
}
