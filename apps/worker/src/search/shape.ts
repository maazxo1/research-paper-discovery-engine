/**
 * The ranking half of a search (doc 06 §3.3–§3.5, §6; ADR-031), shared by `GET /v1/search`
 * (which retrieves on the server) and `POST /v1/search/rank` (whose candidates come from the
 * browser): delta segment, feature-store filters, RRF, sort, page and facets. It needs the
 * feature store and D1, which is why it stays in the Worker.
 */
import { FEATURE_CHUNK_DOCS, type LtrModel, type PriorLevels } from "@rpde/index-format";
import type { Plan } from "@rpde/query-parser";
import {
  contributions,
  FEATURES,
  featureMatrix,
  N_FEATURES,
  type RankedList,
  type RetrievedLists,
  type StaticLookup,
  wireScore,
} from "@rpde/ranking";
import {
  type CitationPrior,
  DELTA_ID_BASE,
  facets,
  fuse,
  type PoolEntry,
  querySignals,
  RERANK_TOP,
  type RerankDecision,
  rankPool,
  rerankDecide,
  sortPool,
} from "@rpde/search";
import type { IndexState } from "../index-state.js";
import { type DeltaCard, type DeltaResult, deltaCards, searchDelta } from "./delta.js";
import { mergeByScore, type ScoredIds } from "./delta-dense.js";
import { type DocFilter, passes } from "./filters.js";
import type { SearchParams } from "./params.js";
import { newNonce, signToken, TOKEN_TTL_S } from "./rerank-token.js";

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
  /** The engines' lists with scores (learned-ranker features); null when not available. */
  readonly signals: RetrievedLists | null;
  /** New papers near the query vector, scored like the dense candidates (ADR-040). */
  readonly deltaDense: ScoredIds | null;
}

/** Explanations show this many of a result's largest feature contributions. */
export const EXPLAIN_TOP_FEATURES = 5;

const SAME_FEATURES = (m: LtrModel): boolean =>
  m.meta.features.length === N_FEATURES && m.meta.features.every((f, i) => f === FEATURES[i]);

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
  /**
   * The rerank token's key and the rerank budget left (0..1), asked only when a token could
   * be issued; null when reranking is not configured.
   */
  readonly rerank?: () => Promise<{ key: CryptoKey; share: number } | null>;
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

  // New papers by meaning. Their scores compare with the base candidates' only when the
  // browser sent those scores (older pages do not).
  const denseScores = c.signals?.dense?.scores;
  const near =
    c.dense !== null && c.deltaDense !== null && denseScores !== undefined ? c.deltaDense : null;
  const nearP: Promise<DeltaResult | null> =
    near === null
      ? Promise.resolve(null)
      : s.time("delta_cards", deltaCards(s.db, near.ids, filter)).catch((e: unknown) => {
          s.log("delta cards failed", e);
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
  const wantsLtr = p.mode === "standard" && p.sort === "relevance";
  const modelP: Promise<LtrModel | null> = wantsLtr
    ? hot.loadModel().catch((e: unknown) => {
        s.log("ltr model failed", e);
        return null;
      })
    : Promise.resolve(null);
  // All citation levels or none: a boost for some candidates only would reorder at random.
  const levelsP: Promise<PriorLevels | null> = wantsLtr
    ? hot.loadPrior().catch((e: unknown) => {
        s.log("citation levels failed", e);
        degraded.add("prior");
        return null;
      })
    : Promise.resolve(null);
  const [delta, nearCards, prep, model, levels] = await Promise.all([
    deltaP,
    nearP,
    prepP,
    modelP,
    levelsP,
  ]);
  const cards = new Map<number, DeltaCard>([...(delta?.cards ?? []), ...(nearCards?.cards ?? [])]);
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
  // New papers that the vector side ranks among the base candidates.
  const confirmed = new Set<number>();
  if (c.dense !== null) {
    let ids: readonly number[] = c.dense;
    if (near !== null && nearCards !== null && denseScores !== undefined) {
      const ok = near.ids.map((id) => nearCards.cards.has(id));
      ids = mergeByScore(
        { ids: [...c.dense], scores: Array.from(denseScores) },
        {
          ids: near.ids.filter((_, i) => ok[i]),
          scores: near.scores.filter((_, i) => ok[i]),
        },
      );
    }
    for (const id of ids) if (id >= DELTA_ID_BASE) confirmed.add(id);
    lists.push({ name: "dense", ids: ids.filter(keep), weight: plan.weights.dense });
  }
  if (delta !== null && delta.ids.length > 0) {
    // This list's first paper is fused beside the base index's best keyword match, so sharing
    // one common word is not enough to be in it: every word, or the vector side's agreement.
    const ids = delta.ids.filter((id) => delta.full.has(id) || confirmed.has(id));
    lists.push({ name: "delta", ids, weight: plan.weights.lexical });
  }
  // No cluster diversification: it cost recall and nDCG on LitSearch (ADR-029).
  let pool = fuse(lists, c.pins.filter(keep));
  if (p.sort !== "relevance") pool = sortPool(pool, p.sort, hot);

  // Learned ranker (doc 06 §5): reorders the base papers of the fused pool. Features use the
  // engines' own ranks and scores, as in training (`ltr.ts dump`).
  const lookup: StaticLookup = (doc) => {
    const src = hot.chunkOf(doc);
    return src === null ? null : { src, i: doc & (FEATURE_CHUNK_DOCS - 1) };
  };
  const q = querySignals(plan, c.df, handle.manifest.corpus.n_docs, c.terms.length);
  const boost = handle.manifest.prior;
  const prior: CitationPrior | null =
    levels === null || boost === undefined
      ? null
      : { beta: boost.beta, level: (doc) => levels.level(doc) };
  let ltr: {
    model: LtrModel;
    /** Final scores (with the boost), and the model's own. */
    scores: Map<number, number>;
    raw: Map<number, number>;
  } | null = null;
  const state = ltrState(
    wantsLtr,
    handle.manifest.ltr !== undefined,
    model,
    c.signals !== null,
    SAME_FEATURES,
  );
  if (state === "degraded") {
    degraded.add("ltr");
    if (model !== null && !SAME_FEATURES(model)) s.log("ltr model features", model.meta.features);
  } else if (state === "ready" && model !== null && c.signals !== null) {
    const r = rankPool(pool, model, q, c.signals, lookup, prior);
    pool = r.pool;
    const byId = (xs: Float64Array) => new Map(r.ranked.map((e, k) => [e.id, xs[k] as number]));
    ltr = { model, scores: byId(r.scores), raw: byId(r.model) };
  }
  const explainLtr = (e: PoolEntry): Record<string, unknown> | null => {
    if (ltr === null || c.signals === null || !ltr.scores.has(e.id)) return null;
    const x = featureMatrix(q, c.signals, [e], lookup, ltr.model.meta.asOfYear);
    const contrib = contributions(ltr.model.forest, x);
    const top = FEATURES.map((f, k) => ({
      feature: f,
      value: x[k] as number,
      contribution: contrib[k] as number,
    }))
      .filter((t) => t.contribution !== 0)
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
      .slice(0, EXPLAIN_TOP_FEATURES)
      .map((t) => ({
        feature: t.feature,
        value: Number.isNaN(t.value) ? null : Number(t.value.toPrecision(6)),
        contribution: Number(t.contribution.toFixed(6)),
      }));
    return {
      score: Number((ltr.raw.get(e.id) as number).toFixed(6)),
      final: Number((ltr.scores.get(e.id) as number).toFixed(6)),
      citation_level: prior === null ? null : prior.level(e.id),
      bias: Number((contrib[N_FEATURES] as number).toFixed(6)),
      top,
    };
  };

  const start = (p.page - 1) * p.size;
  const results = pool.slice(start, start + p.size).map((e) => {
    const isNew = e.id >= DELTA_ID_BASE;
    return {
      doc: e.id,
      is_new: isNew,
      card: isNew ? (cards.get(e.id) ?? null) : null,
      ...(p.explain
        ? {
            explain: {
              pinned: e.pinned,
              lex_rank: e.ranks.lex ?? null,
              dense_rank: e.ranks.dense ?? null,
              delta_rank: e.ranks.delta ?? null,
              rrf: Number(e.score.toFixed(6)),
              ltr: explainLtr(e),
            },
          }
        : {}),
    };
  });

  // Rerank (doc 06 §7): a token for the top results while the day's budget lasts.
  let rerankToken: string | null = null;
  let rerankDocs: number[] = [];
  let rerank: RerankDecision | null = null;
  // Not for the browser's early keyword-only answer: the full answer replaces it moments later.
  if (ltr !== null && p.page === 1 && s.rerank !== undefined && !degraded.has("dense_pending")) {
    // The first page's base papers (at most 25): the browser has their titles and snippets.
    const top = pool
      .slice(0, Math.min(RERANK_TOP, p.size))
      .filter((e) => !e.pinned && (ltr as { scores: Map<number, number> }).scores.has(e.id));
    const scores = top.map((e) => wireScore(ltr?.scores.get(e.id) as number));
    const cfg = await s.rerank().catch((e: unknown) => {
      s.log("rerank config failed", e);
      return null;
    });
    if (cfg !== null) {
      rerank = rerankDecide(top.length, cfg.share);
      if (rerank === "rerank") {
        rerankDocs = top.map((e) => e.id);
        rerankToken = await signToken(cfg.key, {
          q: p.q,
          ids: top.map((e) => e.id),
          s: scores,
          v: handle.v,
          exp: Math.floor(Date.now() / 1000) + TOKEN_TTL_S,
          n: newNonce(),
        });
      }
    }
  }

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
    ...(rerankToken === null ? {} : { rerank_token: rerankToken, rerank_docs: rerankDocs }),
    facets: facets(pool, hot),
    ...(p.explain
      ? {
          stats: {
            ...s.stats,
            delta_rows_read: (delta?.rowsRead ?? 0) + (nearCards?.rowsRead ?? 0),
            features_loaded: prep.loaded.length,
            ltr_model: ltr?.model.meta.modelVersion ?? null,
            rerank,
          },
        }
      : {}),
  };
}

/**
 * Whether the learned ranker runs. "off": not wanted (quick mode, another sort) or the index
 * ships no model, which is a configured state (ADR-034), so the fused order is served without
 * a degradation flag. "degraded": the index declares a model that cannot be used (load failed,
 * no engine signals from an older page, features differ). "ready": score with it.
 */
export function ltrState(
  wanted: boolean,
  declared: boolean,
  model: LtrModel | null,
  hasSignals: boolean,
  sameFeatures: (m: LtrModel) => boolean,
): "off" | "degraded" | "ready" {
  if (!wanted || !declared) return "off";
  return model !== null && hasSignals && sameFeatures(model) ? "ready" : "degraded";
}
