/**
 * The ranking half of a search (doc 06 §3.3–§3.5, §6; ADR-031), shared by `GET /v1/search`
 * (which retrieves on the server) and `POST /v1/search/rank` (whose candidates come from the
 * browser): delta segment, feature-store filters, RRF, sort, page and facets. It needs the
 * feature store and D1, which is why it stays in the Worker.
 */
import { FEATURE_CHUNK_DOCS } from "@rpde/index-format";
import type { Plan } from "@rpde/query-parser";
import type { RankedList } from "@rpde/ranking";
import { DELTA_ID_BASE, facets, fuse, sortPool } from "@rpde/search";
import type { IndexState } from "../index-state.js";
import { type DeltaResult, searchDelta } from "./delta.js";
import { type DocFilter, passes } from "./filters.js";
import type { SearchParams } from "./params.js";

export interface Candidates {
  /** Lexical candidates, best first; null when the lexical engine did not run. */
  readonly lex: readonly number[] | null;
  /** Dense candidates, best first; null when the dense engine did not run. */
  readonly dense: readonly number[] | null;
  /** Navigational pins (base doc ids), in query order. */
  readonly pins: readonly number[];
  /** Base-index document frequency of each lexical term (the delta match guard). */
  readonly df: ReadonlyMap<string, number>;
  /** The lexical terms searched. */
  readonly terms: readonly string[];
}

export interface ShapeInput {
  readonly idx: IndexState;
  readonly db: D1Database;
  readonly params: SearchParams;
  readonly plan: Plan;
  readonly filter: DocFilter;
  readonly warnings: readonly string[];
  readonly candidates: Candidates;
  /** Shared with the caller: engines that degraded before this step. */
  readonly degraded: Set<string>;
  readonly partial: boolean;
  /** Retrieval statistics for `explain=true`. */
  readonly stats?: Readonly<Record<string, unknown>>;
  readonly log: (msg: string, e: unknown) => void;
  /** Wraps the delta query for `server-timing`. */
  readonly time: <T>(name: string, p: Promise<T>) => Promise<T>;
}

export async function rankAndShape(s: ShapeInput): Promise<Record<string, unknown>> {
  const { idx, params: p, plan, filter, candidates: c, degraded } = s;
  const { handle, hot } = idx;

  const deltaP: Promise<DeltaResult | null> = s
    .time("delta", searchDelta(s.db, plan, c.df, handle.manifest.corpus.n_docs, filter))
    .then((d) => {
      if (d.skipped === "guard") degraded.add("delta_lexical");
      return d;
    })
    .catch((e: unknown) => {
      s.log("delta failed", e);
      degraded.add("delta");
      return null;
    });

  const base = new Set<number>([...(c.lex ?? []), ...(c.dense ?? []), ...c.pins]);
  // Centroids are the retrieval side's concern: the caller loaded them if it needed them.
  const prepP = hot.prepare(base, { centroids: false }).catch((e: unknown) => {
    s.log("features failed", e);
    degraded.add("features");
    return { warming: true, loaded: [] as readonly string[] };
  });
  const [delta, prep] = await Promise.all([deltaP, prepP]);
  if (prep.warming) degraded.add("warming");

  const keep = (id: number): boolean => {
    if (id >= DELTA_ID_BASE) return true;
    const chunk = hot.chunkOf(id);
    return chunk === null || passes(filter, chunk, id & (FEATURE_CHUNK_DOCS - 1));
  };
  const lists: RankedList[] = [];
  if (c.lex !== null) {
    lists.push({ name: "lex", ids: c.lex.filter(keep), weight: plan.weights.lexical });
  }
  if (c.dense !== null) {
    lists.push({ name: "dense", ids: c.dense.filter(keep), weight: plan.weights.dense });
  }
  if (delta !== null && delta.ids.length > 0) {
    lists.push({ name: "delta", ids: delta.ids, weight: plan.weights.lexical });
  }
  if (p.mode === "standard" && handle.manifest.ltr === undefined) degraded.add("ltr");

  // No cluster diversification: it cost recall and nDCG on LitSearch (ADR-029).
  let pool = fuse(lists, c.pins.filter(keep));
  if (p.sort !== "relevance") pool = sortPool(pool, p.sort, hot);

  const start = (p.page - 1) * p.size;
  const results = pool.slice(start, start + p.size).map((e) => {
    const isNew = e.id >= DELTA_ID_BASE;
    return {
      doc: e.id,
      is_new: isNew,
      card: isNew ? (delta?.cards.get(e.id) ?? null) : null,
      ...(p.explain
        ? {
            explain: {
              pinned: e.pinned,
              lex_rank: e.ranks.lex ?? null,
              dense_rank: e.ranks.dense ?? null,
              delta_rank: e.ranks.delta ?? null,
              rrf: Number(e.score.toFixed(6)),
            },
          }
        : {}),
    };
  });

  return {
    index_version: handle.v,
    query: {
      raw: p.q,
      class: plan.class,
      terms: c.terms,
      filters: {
        ...filter,
        fields: filter.fields === undefined ? undefined : [...filter.fields],
        subfields: filter.subfields === undefined ? undefined : [...filter.subfields],
      },
      warnings: s.warnings,
    },
    degraded: [...degraded].sort(),
    partial: s.partial,
    pool: pool.length,
    page: p.page,
    size: p.size,
    results,
    facets: facets(pool, hot),
    ...(p.explain
      ? {
          stats: {
            ...s.stats,
            delta_rows_read: delta?.rowsRead ?? 0,
            features_loaded: prep.loaded.length,
          },
        }
      : {}),
  };
}
