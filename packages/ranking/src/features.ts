/**
 * The learning-to-rank feature vector (doc 06 §4): one definition, used by the Worker at
 * serving time and by `tools/eval-runner ltr-dump` to write the training data, so training
 * and serving compute features with the same code (no train/serve skew). The order here is
 * the model's input order; `features.json` lists the same names for the Python trainer and
 * a test keeps the two equal.
 *
 * A feature that does not apply is NaN (LightGBM's missing value): a document not in the
 * lexical list has no lexical score; a document whose feature chunk is not loaded yet
 * (`warming`) has no static features.
 */

export const FEATURES = [
  // query × document, from retrieval
  "lex_rank",
  "lex_score_norm",
  "lex_present",
  "title_coverage",
  "title_all",
  "dense_rank",
  "dense_cos",
  "dense_present",
  "rrf",
  "n_lists",
  // query
  "query_terms",
  "query_idf_max",
  "query_class",
  // document, from the 12-byte feature records (doc 04 §6)
  "cites_log",
  "velocity",
  "citerank_p",
  "pagerank_p",
  "cite_pctl_age",
  "venue_prior",
  "age_years",
  "is_oa",
  "is_preprint",
  "survey_title",
  "has_abstract",
  "retracted",
] as const;
export type FeatureName = (typeof FEATURES)[number];
export const N_FEATURES = FEATURES.length;

/** Index of each feature in the vector. */
export const F = Object.fromEntries(FEATURES.map((n, i) => [n, i])) as Record<FeatureName, number>;

/** Query classes (doc 06 §2.2), numbered as the parser names them. */
export const QUERY_CLASSES = ["navigational", "keyword", "natural", "author"] as const;

/** The static part of a document: a FeatureChunk satisfies this structurally. */
export interface StaticFeatureSource {
  /** Full year, 0 when unknown. */
  year(i: number): number;
  flags(i: number): number;
  citesLog(i: number): number;
  velocity(i: number): number;
  citerankP(i: number): number;
  pagerankP(i: number): number;
  citePctlAge(i: number): number;
  venuePrior(i: number): number;
}

/** Feature-record flag bits (doc 04 §6). */
const FLAG = { oa: 1, retracted: 2, abstract: 4, preprint: 8, survey: 16 } as const;

export interface QuerySignals {
  /** Lexical terms searched. */
  readonly nTerms: number;
  /** max over terms of log(N / df); NaN when no term matched. */
  readonly idfMax: number;
  readonly queryClass: string;
}

export interface CandidateSignals {
  /** 1-based rank in each list, or 0 when absent. */
  readonly lexRank: number;
  readonly denseRank: number;
  /** Raw lexical score and the list's top score (for normalisation). */
  readonly lexScore: number;
  readonly lexTop: number;
  /** Query terms found in the title. */
  readonly titleHits: number;
  /** Dense cosine (asymmetric code score). */
  readonly denseScore: number;
  readonly rrf: number;
  readonly nLists: number;
}

export function idfMax(nDocs: number, df: Iterable<number>): number {
  let best = Number.NaN;
  for (const d of df) {
    if (d <= 0) continue;
    const idf = Math.log(nDocs / d);
    if (!(idf <= best)) best = idf;
  }
  return best;
}

/**
 * Writes one candidate's feature vector into `out` at `off`. `doc`'s static record is
 * `src.fn(i)` with `i` its index in the chunk, or `src` is null while the chunk is cold.
 */
export function extractFeatures(
  out: Float64Array,
  off: number,
  q: QuerySignals,
  c: CandidateSignals,
  src: StaticFeatureSource | null,
  i: number,
  asOfYear: number,
): void {
  const NaN_ = Number.NaN;
  const lex = c.lexRank > 0;
  const dense = c.denseRank > 0;
  out[off + F.lex_rank] = lex ? c.lexRank : NaN_;
  out[off + F.lex_score_norm] = lex && c.lexTop > 0 ? c.lexScore / c.lexTop : NaN_;
  out[off + F.lex_present] = lex ? 1 : 0;
  out[off + F.title_coverage] = lex && q.nTerms > 0 ? c.titleHits / q.nTerms : NaN_;
  out[off + F.title_all] = lex && q.nTerms > 0 ? (c.titleHits >= q.nTerms ? 1 : 0) : NaN_;
  out[off + F.dense_rank] = dense ? c.denseRank : NaN_;
  out[off + F.dense_cos] = dense ? c.denseScore : NaN_;
  out[off + F.dense_present] = dense ? 1 : 0;
  out[off + F.rrf] = c.rrf;
  out[off + F.n_lists] = c.nLists;
  out[off + F.query_terms] = q.nTerms;
  out[off + F.query_idf_max] = q.idfMax;
  const cls = (QUERY_CLASSES as readonly string[]).indexOf(q.queryClass);
  out[off + F.query_class] = cls < 0 ? NaN_ : cls;
  if (src === null) {
    for (let k = F.cites_log; k < N_FEATURES; k++) out[off + k] = NaN_;
    return;
  }
  const flags = src.flags(i);
  const year = src.year(i);
  out[off + F.cites_log] = src.citesLog(i);
  out[off + F.velocity] = src.velocity(i);
  out[off + F.citerank_p] = src.citerankP(i);
  out[off + F.pagerank_p] = src.pagerankP(i);
  out[off + F.cite_pctl_age] = src.citePctlAge(i);
  out[off + F.venue_prior] = src.venuePrior(i);
  out[off + F.age_years] = year > 0 ? Math.max(0, asOfYear - year) : NaN_;
  out[off + F.is_oa] = flags & FLAG.oa ? 1 : 0;
  out[off + F.is_preprint] = flags & FLAG.preprint ? 1 : 0;
  out[off + F.survey_title] = flags & FLAG.survey ? 1 : 0;
  out[off + F.has_abstract] = flags & FLAG.abstract ? 1 : 0;
  out[off + F.retracted] = flags & FLAG.retracted ? 1 : 0;
}

/** The retrieval lists as the engines returned them, before any filtering (best first). */
export interface RetrievedLists {
  readonly lex: {
    readonly ids: ArrayLike<number>;
    readonly scores: ArrayLike<number>;
    /** Query terms found in each result's title. */
    readonly titleHits: ArrayLike<number>;
  } | null;
  readonly dense: { readonly ids: ArrayLike<number>; readonly scores: ArrayLike<number> } | null;
}

/** A fused candidate: its id, RRF score and the lists it came from. */
export interface PoolCandidate {
  readonly id: number;
  readonly score: number;
}

/** Looks up a base document's static record: the chunk and the index within it, or null. */
export type StaticLookup = (doc: number) => { src: StaticFeatureSource; i: number } | null;

/**
 * Feature vectors for `pool`, row-major (`pool.length × N_FEATURES`). Ranks and scores
 * come from `lists`, the engines' own output, so a filter applied afterwards does not change
 * a candidate's features. Used verbatim by the training dump and the Worker.
 */
export function featureMatrix(
  q: QuerySignals,
  lists: RetrievedLists,
  pool: readonly PoolCandidate[],
  lookup: StaticLookup,
  asOfYear: number,
): Float64Array {
  const lexAt = new Map<number, number>();
  const denseAt = new Map<number, number>();
  if (lists.lex !== null) {
    for (let r = lists.lex.ids.length - 1; r >= 0; r--) lexAt.set(lists.lex.ids[r] as number, r);
  }
  if (lists.dense !== null) {
    for (let r = lists.dense.ids.length - 1; r >= 0; r--) {
      denseAt.set(lists.dense.ids[r] as number, r);
    }
  }
  const lexTop =
    lists.lex !== null && lists.lex.scores.length > 0 ? (lists.lex.scores[0] as number) : 0;
  const out = new Float64Array(pool.length * N_FEATURES);
  for (let k = 0; k < pool.length; k++) {
    const p = pool[k] as PoolCandidate;
    const lr = lexAt.get(p.id);
    const dr = denseAt.get(p.id);
    const c: CandidateSignals = {
      lexRank: lr === undefined ? 0 : lr + 1,
      denseRank: dr === undefined ? 0 : dr + 1,
      lexScore: lr === undefined ? 0 : ((lists.lex?.scores[lr] as number) ?? 0),
      lexTop,
      titleHits: lr === undefined ? 0 : ((lists.lex?.titleHits[lr] as number) ?? 0),
      denseScore: dr === undefined ? 0 : ((lists.dense?.scores[dr] as number) ?? 0),
      rrf: p.score,
      nLists: (lr === undefined ? 0 : 1) + (dr === undefined ? 0 : 1),
    };
    const s = lookup(p.id);
    extractFeatures(out, k * N_FEATURES, q, c, s?.src ?? null, s?.i ?? 0, asOfYear);
  }
  return out;
}

/**
 * Scores as they travel from the browser to the Worker: 6 significant digits, which keeps
 * the `/rank` body small. The training dump applies the same rounding, so the model is
 * trained on exactly the values it is served.
 */
export function wireScore(x: number): number {
  return Number.isFinite(x) ? Number(x.toPrecision(6)) : x;
}

export function wireLists(lists: RetrievedLists): RetrievedLists {
  return {
    lex:
      lists.lex === null
        ? null
        : {
            ids: lists.lex.ids,
            scores: Array.from(lists.lex.scores, wireScore),
            titleHits: lists.lex.titleHits,
          },
    dense:
      lists.dense === null
        ? null
        : { ids: lists.dense.ids, scores: Array.from(lists.dense.scores, wireScore) },
  };
}
