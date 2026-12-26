/**
 * Display stores and side files (doc 04 §5, §6, §9, §10, §12): cards, doc records, feature
 * chunks, graph blocks, id maps, autocomplete. Each store takes documents one at a time in
 * doc-id order and hands every file to the sink as soon as it is complete.
 */
import {
  arxivMonth,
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
  type PriorSignal,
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
  writePrior,
  writeSuggest,
} from "@rpde/index-format";
import { priorLevel } from "@rpde/ranking";
import type { SampleDoc, SimLists } from "./load.js";
import type { FileSink } from "./sink.js";
import { U32Vec } from "./vec.js";

export const SNIPPET_CHARS = 300;
export const VENUE_SHORT_CHARS = 48;
/** Whole months before the build month whose arXiv ids go into the recent-ids file. */
export const RECENT_ARXIV_MONTHS = 3;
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

/** Collects items and passes them on in groups of `size` (the last one may be shorter). */
class Grouper<T> {
  private items: T[] = [];
  private index = 0;

  constructor(
    private readonly size: number,
    private readonly emit: (group: readonly T[], index: number) => void,
  ) {}

  add(item: T): void {
    if (this.items.push(item) === this.size) this.flush();
  }

  flush(): void {
    if (this.items.length === 0) return;
    this.emit(this.items, this.index++);
    this.items = [];
  }
}

/** Cards and doc records, one block of each per 512 documents (doc 04 §5). */
export class DocStoreBuilder {
  private readonly group: Grouper<SampleDoc>;

  constructor(v: number, sink: FileSink) {
    this.group = new Grouper(BLOCK_DOCS, (docs, b) => {
      sink.write({ path: paths.card(v, b), bytes: writeCardBlock(docs.map(toCard)) });
      sink.write({ path: paths.doc(v, b), bytes: writeDocBlock(docs.map(toDocRecord)) });
    });
  }

  add(d: SampleDoc): void {
    this.group.add(d);
  }

  finish(): void {
    this.group.flush();
  }
}

/** Feature records, one chunk per 32,768 documents (doc 04 §6). */
export class FeatureBuilder {
  private readonly group: Grouper<Features>;

  constructor(v: number, sink: FileSink) {
    this.group = new Grouper(FEATURE_CHUNK_DOCS, (records, c) =>
      sink.write({ path: paths.feature(v, c), bytes: writeFeatureChunk(records) }),
    );
  }

  add(d: SampleDoc): void {
    this.group.add(toFeatures(d));
  }

  finish(): void {
    this.group.flush();
  }
}

/** Citation levels of all documents in one file (doc 04 §6.1, ADR-047). */
export class PriorBuilder {
  private readonly levels: Uint8Array;

  constructor(
    private readonly v: number,
    nDocs: number,
    private readonly signal: PriorSignal,
    private readonly sink: FileSink,
  ) {
    this.levels = new Uint8Array(nDocs);
  }

  add(d: SampleDoc): void {
    const f = toFeatures(d);
    this.levels[d.docId] = priorLevel(this.signal === "cites_log" ? f.citesLog : f.citePctlAge);
  }

  finish(): void {
    this.sink.write({ path: paths.prior(this.v), bytes: writePrior(this.levels) });
  }
}

/** Adjacency lists of a directed graph in CSR form, in input order. */
function adjacency(n: number, from: Uint32Array, to: Uint32Array) {
  const start = new Uint32Array(n + 1);
  for (const f of from) start[f + 1] = (start[f + 1] as number) + 1;
  for (let i = 0; i < n; i++) start[i + 1] = (start[i + 1] as number) + (start[i] as number);
  const next = start.slice(0, n);
  const list = new Uint32Array(to.length);
  for (let e = 0; e < to.length; e++) {
    const f = from[e] as number;
    const at = next[f] as number;
    next[f] = at + 1;
    list[at] = to[e] as number;
  }
  return (i: number): Uint32Array => list.subarray(start[i] as number, start[i + 1] as number);
}

/**
 * Graph blocks. `edges` are in-corpus citations (`src` cites `dst`). Self-citations and
 * duplicates are dropped. An in-edge carries the citing paper's citerank percentile
 * (`citerankP`, by doc id), so the paper page can list the most important citers first
 * without reading their features.
 */
export function buildGraph(
  v: number,
  citerankP: ArrayLike<number>,
  edges: { readonly src: Uint32Array; readonly dst: Uint32Array },
  sim: SimLists | undefined,
  sink: FileSink,
): { nEdges: number; nSim: number } {
  const n = citerankP.length;
  const inRange = (what: string, src: Uint32Array, dst: Uint32Array): void => {
    if (src.length !== dst.length) throw new RangeError(`${what} edges: src and dst differ`);
    for (let e = 0; e < src.length; e++) {
      const s = src[e] as number;
      const d = dst[e] as number;
      if (s >= n || d >= n) throw new RangeError(`${what} edge ${s}→${d} outside 0..${n - 1}`);
    }
  };
  inRange("graph", edges.src, edges.dst);
  const outs = adjacency(n, edges.src, edges.dst);
  const ins = adjacency(n, edges.dst, edges.src);
  let sims = (_: number): Uint32Array => new Uint32Array(0);
  if (sim !== undefined) {
    inRange("sim", sim.src, sim.dst);
    const self = sim.src.findIndex((s, e) => s === sim.dst[e]);
    if (self >= 0)
      throw new RangeError(`sim edge ${sim.src[self]}→${sim.src[self]} is a self-loop`);
    sims = adjacency(
      n,
      sim.src,
      Uint32Array.from(sim.src, (_, e) => e),
    );
  }
  const neighbours = (node: number, list: Uint32Array): number[] => {
    const sorted = list.slice().sort();
    return Array.from(sorted).filter((x, i) => x !== node && (i === 0 || x !== sorted[i - 1]));
  };
  const simEdge = (e: number): SimEdge => {
    const s = sim as SimLists;
    return {
      doc: s.dst[e] as number,
      score: s.score[e] as number,
      components: s.comp[e] as number,
    };
  };
  let nEdges = 0;
  let nIn = 0;
  const group = new Grouper<GraphNode>(BLOCK_DOCS, (nodes, b) =>
    sink.write({ path: paths.graph(v, b), bytes: writeGraphBlock(nodes) }),
  );
  for (let i = 0; i < n; i++) {
    const out = neighbours(i, outs(i));
    const inn = neighbours(i, ins(i));
    nEdges += out.length;
    nIn += inn.length;
    group.add({
      out,
      in: inn.map((doc) => ({ doc, score: citerankP[doc] as number })),
      sim: Array.from(sims(i), simEdge).sort((a, b) => b.score - a.score || a.doc - b.doc),
    });
  }
  group.flush();
  // Every citation is stored once as OUT and once as IN (doc 05 §7 build gate).
  if (nIn !== nEdges) throw new Error(`graph asymmetric: ${nEdges} OUT vs ${nIn} IN edges`);
  return { nEdges, nSim: sim?.src.length ?? 0 };
}

export interface IdMapStats {
  readonly keys: number;
  /** Keys seen on more than one doc; the lowest doc id keeps the key. */
  readonly duplicates: number;
}

const ID_BUCKETS = 256;

/** External id → doc id, 256 buckets by the key's high byte (doc 04 §10). */
export class IdMapBuilder {
  private readonly buckets = Array.from({ length: ID_BUCKETS }, () => ({
    lo: new U32Vec(64),
    hi: new U32Vec(64),
    doc: new U32Vec(64),
  }));

  private readonly recent = new Map<bigint, number>();
  private readonly recentFrom: number;

  constructor(
    private readonly v: number,
    private readonly sink: FileSink,
    builtAt: string,
  ) {
    const t = new Date(builtAt);
    this.recentFrom = t.getUTCFullYear() * 12 + t.getUTCMonth() - RECENT_ARXIV_MONTHS;
  }

  add(d: SampleDoc): void {
    if (d.doi) this.push(idKey.doi(d.doi), d.docId);
    if (d.arxivId) {
      const key = idKey.arxiv(d.arxivId);
      this.push(key, d.docId);
      if ((arxivMonth(d.arxivId) ?? 0) >= this.recentFrom && !this.recent.has(key)) {
        this.recent.set(key, d.docId);
      }
    }
    if (d.openalexId > 0) this.push(idKey.openalex(d.openalexId), d.docId);
    if (d.s2CorpusId > 0) this.push(idKey.s2(d.s2CorpusId), d.docId);
  }

  private push(key: bigint, doc: number): void {
    const b = this.buckets[idBucket(key)];
    if (b === undefined) throw new RangeError("id bucket");
    b.lo.push(Number(key & 0xffffffffn));
    b.hi.push(Number(key >> 32n));
    b.doc.push(doc);
  }

  finish(): IdMapStats {
    let keys = 0;
    let duplicates = 0;
    // Every bucket is written, empty or not: a missing file would be a 404 on the read path.
    for (const [i, { lo, hi, doc }] of this.buckets.entries()) {
      const seen = new Map<bigint, number>();
      for (let e = 0; e < doc.length; e++) {
        const key = (BigInt(hi.get(e)) << 32n) | BigInt(lo.get(e));
        if (seen.has(key)) duplicates++;
        else seen.set(key, doc.get(e));
      }
      keys += seen.size;
      this.sink.write({
        path: paths.idmap(this.v, i),
        bytes: writeIdMap(Array.from(seen, ([key, d]) => ({ key, doc: d }))),
      });
    }
    this.sink.write({
      path: paths.recentArxiv(this.v),
      bytes: writeIdMap(Array.from(this.recent, ([key, doc]) => ({ key, doc }))),
    });
    return { keys, duplicates };
  }
}

/**
 * Autocomplete (doc 04 §12): paper titles, partitioned by `suggestPrefix`, at most 2,000 per
 * partition (the heaviest kept). Weight = citations bucket × 256 + PageRank percentile.
 * `suggest/index.json` lists the partitions, so the browser never asks for a missing file.
 */
export class SuggestBuilder {
  private readonly parts = new Map<string, Suggestion[]>();

  constructor(
    private readonly v: number,
    private readonly sink: FileSink,
  ) {}

  add(d: SampleDoc): void {
    if (!d.title) return;
    const p = suggestPrefix(d.title);
    let list = this.parts.get(p);
    if (list === undefined) {
      list = [];
      this.parts.set(p, list);
    }
    list.push({
      label: d.title,
      kind: SuggestKind.paper,
      ref: d.docId,
      weight: d.citesLog * 256 + d.pagerankP,
    });
    // Titles that can no longer make the cut are let go as the corpus streams by.
    if (list.length >= 2 * SUGGEST_MAX_ENTRIES) heaviest(list);
  }

  finish(): void {
    const prefixes = [...this.parts.keys()].sort();
    for (const p of prefixes) {
      const list = this.parts.get(p) as Suggestion[];
      heaviest(list);
      this.sink.write({ path: paths.suggest(this.v, p), bytes: writeSuggest(list) });
    }
    this.sink.write({
      path: `idx/v${this.v}/suggest/index.json`,
      bytes: new TextEncoder().encode(`${JSON.stringify({ prefixes })}\n`),
    });
  }
}

/** Sorts by weight (ties: lowest doc id) and cuts to the partition limit, in place. */
function heaviest(list: Suggestion[]): void {
  list.sort((a, b) => b.weight - a.weight || a.ref - b.ref);
  if (list.length > SUGGEST_MAX_ENTRIES) list.length = SUGGEST_MAX_ENTRIES;
}
