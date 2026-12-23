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
  const meta = JSON.parse(await readFile(join(dir, "meta.json"), "utf8")) as SampleMeta;
  if (meta.n_docs !== docs.length) throw new Error("meta.n_docs does not match docs.parquet");
  return { docs, edges, arrays, meta };
}
