/**
 * Paper lookups over the static index (doc 07 §4): public key → doc id → card, doc record
 * and citation graph. The browser's paper page and the Worker's optional `/v1/papers/{key}`
 * both use this; only the source and the read budget differ.
 *
 * Blocks are cached (small LRU per kind), because a paper page and its neighbours usually
 * share blocks: doc ids are cluster-major (doc 04 §2.2).
 */
import {
  BLOCK_SHIFT,
  type Card,
  CardBlockReader,
  CardFlag,
  DocBlockReader,
  type DocRecord,
  GraphBlockReader,
  IdMapReader,
  idBucket,
  normalizeArxiv,
  normalizeDoi,
  parsePaperKey,
  paths,
  type SimEdge,
} from "@rpde/index-format";
import {
  EGO_CAPS,
  type EgoCaps,
  type EgoEdge,
  type EgoRole,
  egoEdges,
  egoNodes,
  linkBlocksFor,
} from "./ego.js";
import type { IndexHandle } from "./open.js";
import { type AssetSource, ReadBudgetError } from "./source.js";

export interface PaperSummary {
  readonly key: string;
  readonly title: string;
  readonly authors: readonly string[];
  readonly nAuthors: number;
  readonly venue: string;
  readonly year: number | null;
  readonly cites: number;
  readonly openAccess: boolean;
  readonly retracted: boolean;
  readonly preprint: boolean;
}

export interface PaperView extends PaperSummary {
  readonly abstract: string;
  readonly venueName: string;
  readonly pubDate: string | null;
  readonly ids: {
    readonly openalex: string | null;
    readonly doi: string | null;
    readonly arxiv: string | null;
  };
  readonly oaUrl: string | null;
  /** Total authors are in `nAuthors`; this lists up to 10. */
  readonly authorList: readonly string[];
  readonly nRefsExternal: number;
  readonly references: NeighbourList;
  readonly citations: NeighbourList;
  /** Similar papers (graph SIM section, doc 04 §9), best first. */
  readonly similar: SimilarList;
}

/** Why a paper is similar: each signal whose 2-bit bucket is medium or high. */
export type SimilarReason = "cited-together" | "shared-references" | "similar-text";

export interface SimilarPaper extends PaperSummary {
  readonly reasons: readonly SimilarReason[];
}

export interface SimilarList {
  readonly total: number;
  readonly items: readonly SimilarPaper[];
  readonly partial: boolean;
}

const REASONS: readonly SimilarReason[] = ["cited-together", "shared-references", "similar-text"];

/** Components byte: cocite | coupling << 2 | emb << 4 (2-bit buckets, 0 = absent). */
export function similarReasons(components: number): SimilarReason[] {
  return REASONS.filter((_, k) => ((components >> (2 * k)) & 3) >= 2);
}

export interface NeighbourList {
  /** In-corpus total. */
  readonly total: number;
  readonly items: readonly PaperSummary[];
  /** True when the read budget ran out before `limit` items were read. */
  readonly partial: boolean;
}

export interface EgoNode {
  readonly doc: number;
  readonly roles: readonly EgoRole[];
  /** Null when its card could not be read (read budget). */
  readonly paper: PaperSummary | null;
}

export interface EgoGraph {
  readonly center: number;
  readonly nodes: readonly EgoNode[];
  readonly edges: readonly EgoEdge[];
  /** Totals before the caps. */
  readonly totals: {
    readonly references: number;
    readonly citations: number;
    readonly similar: number;
  };
  /** Some neighbour-to-neighbour edges were not read (block cap or read budget). */
  readonly edgesPartial: boolean;
}

export interface PaperOptions {
  /** Neighbours to list per direction (default 10). */
  readonly neighbours?: number;
}

class Lru<V> {
  private readonly map = new Map<number, Promise<V>>();
  constructor(private readonly cap: number) {}
  get(k: number, load: () => Promise<V>): Promise<V> {
    let v = this.map.get(k);
    if (v !== undefined) {
      this.map.delete(k);
      this.map.set(k, v);
      return v;
    }
    v = load();
    v.catch(() => this.map.delete(k));
    this.map.set(k, v);
    if (this.map.size > this.cap) this.map.delete(this.map.keys().next().value as number);
    return v;
  }
}

export function summarize(card: Card): PaperSummary {
  return {
    key: card.key,
    title: card.title,
    authors: card.authors,
    nAuthors: card.nAuthors,
    venue: card.venueShort,
    year: card.year === 0 ? null : card.year,
    cites: card.cites,
    openAccess: (card.flags & CardFlag.openAccess) !== 0,
    retracted: (card.flags & CardFlag.retracted) !== 0,
    preprint: (card.flags & CardFlag.preprint) !== 0,
  };
}

/** Does the doc record carry the id the key names? Guards against 64-bit hash collisions. */
function recordHasKey(rec: DocRecord, key: string): boolean {
  const k = key.trim();
  const oa = /^(?:oa:)?(?:https?:\/\/openalex\.org\/)?W(\d+)$/i.exec(k);
  if (oa) return rec.openalexId === Number(oa[1]);
  if (/^arxiv:/i.test(k)) return normalizeArxiv(rec.arxivId) === normalizeArxiv(k);
  if (/^s2:/i.test(k)) return true; // S2 ids are not in the doc record; 2^-64 collision odds
  return rec.doi !== "" && normalizeDoi(rec.doi) === normalizeDoi(k);
}

export class PaperReader {
  private readonly cards: Lru<CardBlockReader>;
  private readonly docs: Lru<DocBlockReader>;
  private readonly graphs: Lru<GraphBlockReader>;
  private readonly idmaps: Lru<IdMapReader>;

  constructor(
    readonly index: IndexHandle,
    private readonly source: AssetSource,
    cacheBlocks = 16,
  ) {
    this.cards = new Lru(cacheBlocks);
    this.docs = new Lru(cacheBlocks);
    this.graphs = new Lru(cacheBlocks);
    this.idmaps = new Lru(cacheBlocks);
  }

  private async file(path: string): Promise<Uint8Array> {
    const b = await this.source.get(path);
    if (b === null) throw new Error(`index file ${path} is missing`);
    return b;
  }

  private cardBlock(doc: number): Promise<CardBlockReader> {
    const b = doc >>> BLOCK_SHIFT;
    return this.cards.get(
      b,
      async () => new CardBlockReader(await this.file(paths.card(this.index.v, b))),
    );
  }

  private docBlock(doc: number): Promise<DocBlockReader> {
    const b = doc >>> BLOCK_SHIFT;
    return this.docs.get(
      b,
      async () => new DocBlockReader(await this.file(paths.doc(this.index.v, b))),
    );
  }

  private graphBlock(doc: number): Promise<GraphBlockReader> {
    const b = doc >>> BLOCK_SHIFT;
    return this.graphs.get(
      b,
      async () => new GraphBlockReader(await this.file(paths.graph(this.index.v, b))),
    );
  }

  /**
   * In-corpus citation lists of `doc` (ascending ids): one graph block read, shared with
   * the other papers of its block. Structurally a `CitationGraph` for citation expansion.
   */
  async links(doc: number): Promise<{ out: Uint32Array; in: Uint32Array }> {
    if (!(Number.isInteger(doc) && doc >= 0 && doc < this.index.manifest.corpus.n_docs)) {
      throw new RangeError(`links: doc ${doc} is not in the index`);
    }
    const g = await this.graphBlock(doc);
    const i = doc & ((1 << BLOCK_SHIFT) - 1);
    return { out: g.out(i), in: g.in(i).docs };
  }

  /** Doc id for a public key (or a pasted W-id / DOI), or null when unknown or malformed. */
  async resolve(key: string): Promise<number | null> {
    const hash = parsePaperKey(key);
    if (hash === null) return null;
    const bucket = idBucket(hash);
    const map = await this.idmaps.get(
      bucket,
      async () => new IdMapReader(await this.file(paths.idmap(this.index.v, bucket))),
    );
    const doc = map.lookup(hash);
    return doc < 0 || doc >= this.index.manifest.corpus.n_docs ? null : doc;
  }

  async card(doc: number): Promise<Card> {
    return (await this.cardBlock(doc)).card(doc & ((1 << BLOCK_SHIFT) - 1));
  }

  /**
   * Cards for many docs, reading each block once. Missing reads (budget) are skipped.
   *
   * With `onBlock`, the docs are taken to be in display order: the block holding the first
   * doc is read on its own first, so the top results can be shown before the other blocks
   * (which then load in parallel) have shared its bandwidth. `onBlock` is called with the
   * cards read so far after each block.
   */
  async cardsOf(
    docs: readonly number[],
    onBlock?: (cards: ReadonlyMap<number, Card>) => void,
  ): Promise<{ cards: Map<number, Card>; partial: boolean }> {
    const cards = new Map<number, Card>();
    let partial = false;
    const blocks = [...new Set(docs.map((d) => d >>> BLOCK_SHIFT))];
    const read = async (b: number) => {
      try {
        const r = await this.cardBlock(b << BLOCK_SHIFT);
        for (const d of docs)
          if (d >>> BLOCK_SHIFT === b) cards.set(d, r.card(d & ((1 << BLOCK_SHIFT) - 1)));
        onBlock?.(cards);
      } catch (e) {
        if (!(e instanceof ReadBudgetError)) throw e;
        partial = true;
      }
    };
    const [lead, ...rest] = blocks;
    if (onBlock !== undefined && lead !== undefined) {
      await read(lead);
      await Promise.all(rest.map(read));
    } else {
      await Promise.all(blocks.map(read));
    }
    return { cards, partial };
  }

  /**
   * Abstracts for many docs, best effort. A doc block is ~370 KB, so at most `maxBlocks` are
   * read, those holding the most of `docs` first; docs in the other blocks, or in a block that
   * could not be read, are missing from the result (Deep Search, doc 16 §3).
   */
  async abstractsOf(docs: readonly number[], maxBlocks: number): Promise<Map<number, string>> {
    const byBlock = new Map<number, number[]>();
    for (const d of new Set(docs)) {
      const b = d >>> BLOCK_SHIFT;
      const ids = byBlock.get(b);
      if (ids === undefined) byBlock.set(b, [d]);
      else ids.push(d);
    }
    const blocks = [...byBlock.values()].sort(
      (a, b) => b.length - a.length || (a[0] as number) - (b[0] as number),
    );
    const out = new Map<number, string>();
    await Promise.all(
      blocks.slice(0, maxBlocks).map(async (ids) => {
        try {
          const r = await this.docBlock(ids[0] as number);
          for (const d of ids) out.set(d, r.doc(d & ((1 << BLOCK_SHIFT) - 1)).abstract);
        } catch {
          // The caller has the card's snippet for these.
        }
      }),
    );
    return out;
  }

  /**
   * The ego graph of the paper `key` names (see ego.ts), or null when the key does not
   * resolve. Reads: its graph block, the nodes' card blocks, up to `caps.linkBlocks` graph
   * blocks for edges between neighbours.
   */
  async ego(key: string, caps: EgoCaps = EGO_CAPS): Promise<EgoGraph | null> {
    const center = await this.resolve(key);
    if (center === null) return null;
    const mask = (1 << BLOCK_SHIFT) - 1;
    const [docR, g] = await Promise.all([this.docBlock(center), this.graphBlock(center)]);
    if (!recordHasKey(docR.doc(center & mask), key)) return null;
    const i = center & mask;
    const input = { center, out: g.out(i), in: g.in(i), sim: g.sim(i) };
    const ids = egoNodes(input, caps);
    const docs = ids.map((n) => n.doc);

    const blocks = linkBlocksFor(
      docs.filter((d) => d !== center),
      caps.linkBlocks,
    );
    const outOf = new Map<number, Uint32Array>();
    let edgesPartial = blocks.length < new Set(docs.map((d) => d >>> BLOCK_SHIFT)).size;
    const readLinks = async (b: number) => {
      try {
        const r = await this.graphBlock(b << BLOCK_SHIFT);
        for (const d of docs) if (d >>> BLOCK_SHIFT === b) outOf.set(d, r.out(d & mask));
      } catch (e) {
        if (!(e instanceof ReadBudgetError)) throw e;
        edgesPartial = true;
      }
    };
    const [cards] = await Promise.all([this.cardsOf(docs), ...blocks.map(readLinks)]);
    const card = (d: number) => {
      const c = cards.cards.get(d);
      return c === undefined ? null : summarize(c);
    };
    return {
      center,
      nodes: ids.map((n) => ({ ...n, paper: card(n.doc) })),
      edges: egoEdges(input, ids, outOf),
      totals: {
        references: input.out.length,
        citations: input.in.docs.length,
        similar: input.sim.length,
      },
      edgesPartial,
    };
  }

  /** The paper's doc id and similar papers, best first (one id-map and one graph block). */
  async similarTo(key: string): Promise<{ doc: number; similar: SimEdge[] } | null> {
    const doc = await this.resolve(key);
    if (doc === null) return null;
    return { doc, similar: (await this.graphBlock(doc)).sim(doc & ((1 << BLOCK_SHIFT) - 1)) };
  }

  /** The stored record of a paper (one id-map and one doc block), or null when unknown. */
  async record(key: string): Promise<DocRecord | null> {
    const doc = await this.resolve(key);
    if (doc === null) return null;
    const rec = (await this.docBlock(doc)).doc(doc & ((1 << BLOCK_SHIFT) - 1));
    return recordHasKey(rec, key) ? rec : null;
  }

  /** The full paper page data, or null when the key does not resolve. */
  async paper(key: string, opts: PaperOptions = {}): Promise<PaperView | null> {
    const doc = await this.resolve(key);
    if (doc === null) return null;
    const i = doc & ((1 << BLOCK_SHIFT) - 1);
    const [cardR, docR, graphR] = await Promise.all([
      this.cardBlock(doc),
      this.docBlock(doc),
      this.graphBlock(doc),
    ]);
    const rec = docR.doc(i);
    if (!recordHasKey(rec, key)) return null;
    const card = cardR.card(i);
    const limit = opts.neighbours ?? 10;

    // References: no per-edge score, so prefer the blocks holding the most of them (fewest
    // reads), then the most cited. Citations: highest citerank of the citing paper first.
    const out = [...graphR.out(i)];
    const inn = graphR.in(i);
    const citers = [...inn.docs]
      .map((d, j) => ({ d, s: inn.scores[j] as number }))
      .sort((a, b) => b.s - a.s || a.d - b.d)
      .slice(0, limit)
      .map((x) => x.d);
    const refs = pickByBlock(out, limit);
    const sims = graphR.sim(i);
    const simTop = sims.slice(0, limit);
    const [refCards, citeCards, simCards] = [
      await this.cardsOf(refs),
      await this.cardsOf(citers),
      await this.cardsOf(simTop.map((e) => e.doc)),
    ];
    const list = (
      ids: number[],
      got: { cards: Map<number, Card>; partial: boolean },
      total: number,
    ): NeighbourList => ({
      total,
      items: ids.flatMap((d) => {
        const c = got.cards.get(d);
        return c === undefined ? [] : [summarize(c)];
      }),
      partial: got.partial,
    });
    const refItems = list(refs, refCards, out.length);

    return {
      ...summarize(card),
      abstract: rec.abstract,
      venueName: rec.venueName,
      pubDate: rec.pubDate === "" ? null : rec.pubDate,
      ids: {
        openalex: rec.openalexId > 0 ? `W${rec.openalexId}` : null,
        doi: rec.doi === "" ? null : rec.doi,
        arxiv: rec.arxivId === "" ? null : rec.arxivId,
      },
      oaUrl: rec.oaUrl === "" ? null : rec.oaUrl,
      authorList: rec.authors.map((a) => a.name),
      nRefsExternal: rec.nRefsExternal,
      references: { ...refItems, items: [...refItems.items].sort((a, b) => b.cites - a.cites) },
      citations: list(citers, citeCards, inn.docs.length),
      similar: {
        total: sims.length,
        items: simTop.flatMap((e) => {
          const c = simCards.cards.get(e.doc);
          return c === undefined
            ? []
            : [{ ...summarize(c), reasons: similarReasons(e.components) }];
        }),
        partial: simCards.partial,
      },
    };
  }
}

/** Up to `limit` ids, taking whole blocks with the most ids first (fewest block reads). */
export function pickByBlock(ids: readonly number[], limit: number): number[] {
  const byBlock = new Map<number, number[]>();
  for (const d of ids) {
    const b = d >>> BLOCK_SHIFT;
    const l = byBlock.get(b);
    if (l === undefined) byBlock.set(b, [d]);
    else l.push(d);
  }
  const groups = [...byBlock.entries()].sort((a, b) => b[1].length - a[1].length || a[0] - b[0]);
  const out: number[] = [];
  for (const [, g] of groups) {
    for (const d of g) {
      if (out.length >= limit) return out;
      out.push(d);
    }
  }
  return out;
}
