/**
 * Display stores and side files (doc 04 §5, §6, §9, §10, §12): cards, doc records, feature
 * chunks, graph blocks, id maps, autocomplete. Pure functions from the loaded sample to
 * `{path, bytes}` lists, so the end-to-end test can run them without touching the disk.
 */
import {
  BLOCK_DOCS,
  CARD_MAX_AUTHORS,
  type Card,
  CardFlag,
  DOC_MAX_AUTHORS,
  type DocRecord,
  FEATURE_CHUNK_DOCS,
  FeatureFlag,
  type Features,
  type GraphNode,
  idBucket,
  idKey,
  paperKey,
  paths,
  type SimEdge,
  SUGGEST_MAX_ENTRIES,
  type Suggestion,
  SuggestKind,
  suggestPrefix,
  writeCardBlock,
  writeDocBlock,
  writeFeatureChunk,
  writeGraphBlock,
  writeIdMap,
  writeSuggest,
} from "@rpde/index-format";
import type { SampleDoc, SimLists } from "./load.js";

export interface OutFile {
  readonly path: string;
  readonly bytes: Uint8Array;
}

export const SNIPPET_CHARS = 300;
export const VENUE_SHORT_CHARS = 48;
const UNKNOWN_ENTITY = 0xffffffff;

/** Cut `text` to at most `max` characters at a word boundary, adding an ellipsis when cut. */
export function cutAtWord(text: string, max: number): string {
  const t = text.trim();
  if (t.length <= max) return t;
  const head = t.slice(0, max);
  const space = head.lastIndexOf(" ");
  const cut = space > max * 0.6 ? head.slice(0, space) : head;
  return `${cut.replace(/[\s,;:.–—-]+$/u, "")}…`;
}

/** Feature flags → card flags (the card has its own, smaller flag set). */
export function cardFlags(featureFlags: number): number {
  let f = 0;
  if (featureFlags & FeatureFlag.openAccess) f |= CardFlag.openAccess;
  if (featureFlags & FeatureFlag.retracted) f |= CardFlag.retracted;
  if (featureFlags & FeatureFlag.preprint) f |= CardFlag.preprint;
  return f;
}

export function toCard(d: SampleDoc): Card {
  return {
    key: paperKey(d),
    title: d.title,
    nAuthors: d.authors.length,
    authors: d.authors.slice(0, CARD_MAX_AUTHORS),
    venueShort: cutAtWord(d.venue, VENUE_SHORT_CHARS),
    year: d.year,
    cites: d.citedBy,
    flags: cardFlags(d.flags),
    snippet: cutAtWord(d.abstract, SNIPPET_CHARS),
  };
}

export function toDocRecord(d: SampleDoc): DocRecord {
  return {
    openalexId: d.openalexId,
    title: d.title,
    abstract: d.abstract,
    authors: d.authors
      .slice(0, DOC_MAX_AUTHORS)
      .map((name) => ({ entityId: UNKNOWN_ENTITY, name })),
    nAuthors: d.authors.length,
    venueName: d.venue,
    doi: d.doi,
    arxivId: d.arxivId,
    oaUrl: d.oaUrl,
    pubDate: d.pubDate,
    nRefsExternal: d.nRefsExternal,
  };
}

export function toFeatures(d: SampleDoc): Features {
  return {
    year: d.year,
    field: d.field,
    subfield: d.subfield,
    flags: d.flags,
    citesLog: d.citesLog,
    velocity: d.velocity,
    citerankP: d.citerankP,
    pagerankP: d.pagerankP,
    citePctlAge: d.citePctlAge,
    venuePrior: d.venuePrior,
  };
}

function blocks<T>(items: readonly T[], size: number): T[][] {
  const out: T[][] = [];
  for (let i = 0; i < items.length; i += size) out.push(items.slice(i, i + size));
  return out;
}

export function buildCardsAndDocs(v: number, docs: readonly SampleDoc[]): OutFile[] {
  const out: OutFile[] = [];
  blocks(docs, BLOCK_DOCS).forEach((blk, b) => {
    out.push({ path: paths.card(v, b), bytes: writeCardBlock(blk.map(toCard)) });
    out.push({ path: paths.doc(v, b), bytes: writeDocBlock(blk.map(toDocRecord)) });
  });
  return out;
}

export function buildFeatures(v: number, docs: readonly SampleDoc[]): OutFile[] {
  return blocks(docs, FEATURE_CHUNK_DOCS).map((chunk, c) => ({
    path: paths.feature(v, c),
    bytes: writeFeatureChunk(chunk.map(toFeatures)),
  }));
}

/**
 * Graph blocks. `edges` are in-corpus citations (`src` cites `dst`). Self-citations and
 * duplicates are dropped. An in-edge carries the citing paper's citerank percentile, so the
 * paper page can list the most important citers first without reading their features.
 */
export function buildGraph(
  v: number,
  docs: readonly SampleDoc[],
  edges: { readonly src: Uint32Array; readonly dst: Uint32Array },
  sim?: SimLists,
): { files: OutFile[]; nEdges: number; nSim: number } {
  const n = docs.length;
  const outs: number[][] = Array.from({ length: n }, () => []);
  const ins: number[][] = Array.from({ length: n }, () => []);
  for (let i = 0; i < edges.src.length; i++) {
    const s = edges.src[i] as number;
    const d = edges.dst[i] as number;
    if (s >= n || d >= n) throw new RangeError(`graph edge ${s}→${d} outside 0..${n - 1}`);
    if (s === d) continue;
    outs[s]?.push(d);
    ins[d]?.push(s);
  }
  const uniq = (a: number[]): number[] => {
    a.sort((x, y) => x - y);
    return a.filter((x, i) => i === 0 || x !== a[i - 1]);
  };
  const sims: SimEdge[][] = Array.from({ length: n }, () => []);
  let nSim = 0;
  if (sim !== undefined) {
    for (let e = 0; e < sim.src.length; e++) {
      const s = sim.src[e] as number;
      const d = sim.dst[e] as number;
      if (s >= n || d >= n) throw new RangeError(`sim edge ${s}→${d} outside 0..${n - 1}`);
      if (s === d) throw new RangeError(`sim edge ${s}→${s} is a self-loop`);
      (sims[s] as SimEdge[]).push({
        doc: d,
        score: sim.score[e] as number,
        components: sim.comp[e] as number,
      });
      nSim++;
    }
  }
  let nEdges = 0;
  let nIn = 0;
  const nodes: GraphNode[] = docs.map((_, i) => {
    const out = uniq(outs[i] ?? []);
    nEdges += out.length;
    const inn = uniq(ins[i] ?? []).map((doc) => ({
      doc,
      score: (docs[doc] as SampleDoc).citerankP,
    }));
    nIn += inn.length;
    const near = (sims[i] as SimEdge[]).sort((a, b) => b.score - a.score || a.doc - b.doc);
    return { out, in: inn, sim: near };
  });
  // Every citation is stored once as OUT and once as IN (doc 05 §7 build gate).
  if (nIn !== nEdges) throw new Error(`graph asymmetric: ${nEdges} OUT vs ${nIn} IN edges`);
  const files = blocks(nodes, BLOCK_DOCS).map((blk, b) => ({
    path: paths.graph(v, b),
    bytes: writeGraphBlock(blk),
  }));
  return { files, nEdges, nSim };
}

export interface IdMapStats {
  readonly keys: number;
  /** Keys seen on more than one doc; the lowest doc id keeps the key. */
  readonly duplicates: number;
}

/** External id → doc id, 256 buckets by the key's high byte (doc 04 §10). */
export function buildIdMaps(
  v: number,
  docs: readonly SampleDoc[],
): { files: OutFile[]; stats: IdMapStats } {
  const seen = new Map<bigint, number>();
  let duplicates = 0;
  const add = (key: bigint, doc: number): void => {
    if (seen.has(key)) duplicates++;
    else seen.set(key, doc);
  };
  for (const d of docs) {
    if (d.doi) add(idKey.doi(d.doi), d.docId);
    if (d.arxivId) add(idKey.arxiv(d.arxivId), d.docId);
    if (d.openalexId > 0) add(idKey.openalex(d.openalexId), d.docId);
    if (d.s2CorpusId > 0) add(idKey.s2(d.s2CorpusId), d.docId);
  }
  const buckets: { key: bigint; doc: number }[][] = Array.from({ length: 256 }, () => []);
  for (const [key, doc] of seen) buckets[idBucket(key)]?.push({ key, doc });
  // Every bucket is written, empty or not: a missing file would be a 404 on the read path.
  const files = buckets.map((entries, b) => ({
    path: paths.idmap(v, b),
    bytes: writeIdMap(entries),
  }));
  return { files, stats: { keys: seen.size, duplicates } };
}

/**
 * Autocomplete (doc 04 §12): paper titles, partitioned by `suggestPrefix`, at most 2,000 per
 * partition (the heaviest kept). Weight = citations bucket × 256 + PageRank percentile.
 * Author, topic and venue suggestions need entity ids and arrive with `ent/` in Phase 3.
 * `suggest/index.json` lists the partitions, so the browser never asks for a missing file.
 */
export function buildSuggest(v: number, docs: readonly SampleDoc[]): OutFile[] {
  const parts = new Map<string, Suggestion[]>();
  for (const d of docs) {
    if (!d.title) continue;
    const p = suggestPrefix(d.title);
    let list = parts.get(p);
    if (list === undefined) {
      list = [];
      parts.set(p, list);
    }
    list.push({
      label: d.title,
      kind: SuggestKind.paper,
      ref: d.docId,
      weight: d.citesLog * 256 + d.pagerankP,
    });
  }
  const prefixes = [...parts.keys()].sort();
  const files: OutFile[] = prefixes.map((p) => {
    const list = (parts.get(p) as Suggestion[])
      .sort((a, b) => b.weight - a.weight || a.ref - b.ref)
      .slice(0, SUGGEST_MAX_ENTRIES);
    return { path: paths.suggest(v, p), bytes: writeSuggest(list) };
  });
  files.push({
    path: `idx/v${v}/suggest/index.json`,
    bytes: new TextEncoder().encode(`${JSON.stringify({ prefixes })}\n`),
  });
  return files;
}
