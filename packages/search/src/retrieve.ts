/**
 * Candidate retrieval for one search (doc 06 §3.1–§3.2, ADR-031): the lexical engine over the
 * query's packs and the dense engine over the probed clusters, in one per-search read budget.
 * The same function runs in the browser (the web app's search), in the Worker (the
 * `GET /v1/search` fallback) and in the evaluation runner, so the served path is the
 * evaluated one. Engine failures degrade instead of throwing.
 *
 *   wave A  packs ∥ (query vector → probe choice → cluster files), sharing `waveReads`
 *   wave B  at most `maxTails` lexical tails
 */
import {
  type AssetSource,
  BudgetedSource,
  type IndexHandle,
  ReadBudgetError,
  type ReadLimits,
  SEARCH_READ_LIMITS,
} from "@rpde/index-access";
import type { Centroids } from "@rpde/index-format";
import type { LexTerm, Plan } from "@rpde/query-parser";
import type { Accumulator } from "./accumulator.js";
import { type DenseResult, searchDense } from "./dense.js";
import { type LexicalResult, packPaths, searchLexical } from "./lexical.js";

/** How much work one search may do. All three named budgets are measured (spike 08). */
export interface RetrievalBudget {
  /** Lexical terms used, in the plan's order (most informative first). */
  readonly maxTerms: number;
  /** Words also tried as surnames (each may cost a pack read; terms and guesses ≤ `maxTerms`). */
  readonly nameGuesses: number;
  /** See `LexicalOptions.nameRatio`; default `DEFAULT_NAME_RATIO`. */
  readonly nameRatio?: number;
  /** Lexical candidates returned. */
  readonly lexK: number;
  /** Postings scored before the lexical engine stops. */
  readonly workBudget: number;
  /** Lexical tails read in wave B. */
  readonly maxTails: number;
  /** Dense candidates returned. */
  readonly denseTop: number;
  /** Wave A reads shared by packs and cluster files. */
  readonly waveReads: number;
  /** Cluster-file bytes allowed past the minimum probes. */
  readonly denseBytes: number;
  /** Most clusters opened; default: the index's `nprobe_max`. */
  readonly denseProbes?: number;
  /** How much farther than the nearest cluster one may be to be opened (ADR-048). */
  readonly denseSlack?: number;
  /** Hard limits on all reads of the search. */
  readonly limits: ReadLimits;
}

/**
 * The evaluated production row (C0): what the web app runs in the browser. The dense settings
 * keep 88.8% of the exact top 10 of short queries at 1M papers, for 1 MB on average (ADR-048).
 */
export const BROWSER_BUDGET: RetrievalBudget = {
  maxTerms: 12,
  nameGuesses: 4,
  lexK: 300,
  workBudget: 200_000,
  maxTails: 2,
  denseTop: 100,
  waveReads: 36,
  denseBytes: 1500 * 1024,
  denseProbes: 24,
  denseSlack: 0.4,
  // Static files are free and the browser has no CPU limit, so download time sets these
  // (ADR-048): 12 packs and 24 clusters, then 2 tails.
  limits: { maxReads: 38, maxBytes: 3 * 1024 * 1024 },
};

/**
 * With filters the browser cannot filter during retrieval (the feature store stays in the
 * Worker), so it over-fetches and the Worker post-filters (ADR-031).
 */
export const BROWSER_FILTERED_BUDGET: RetrievalBudget = {
  ...BROWSER_BUDGET,
  lexK: 1000,
  denseTop: 400,
};

/**
 * Server-side retrieval (`GET /v1/search`: API clients and the browser's fallback). Smaller,
 * because Workers Free allows 10 ms of CPU per request (spike 08).
 */
export const SERVER_BUDGET: RetrievalBudget = {
  maxTerms: 6,
  nameGuesses: 0,
  lexK: 300,
  workBudget: 20_000,
  maxTails: 0,
  denseTop: 100,
  waveReads: 12,
  denseBytes: 400 * 1024,
  limits: SEARCH_READ_LIMITS,
};

export interface RetrieveOptions {
  readonly budget: RetrievalBudget;
  /**
   * The query vector, or null when there is none (no dense text, embedding failed or not
   * allowed). Awaited only by the dense side, so lexical reads start at once.
   */
  readonly vector: Promise<Float32Array | null>;
  /** The IVF centroids; called only when there is a vector. */
  readonly centroids: () => Promise<Centroids>;
  /** Documents rejected here never become candidates (filters, when the caller has them). */
  readonly accept?: (doc: number) => boolean;
  readonly accumulator?: Accumulator;
  readonly limits?: ReadLimits;
  /**
   * Called once the lexical side has finished (null when it did not run or failed), before
   * the dense side may have: lets the web app show keyword results early (ADR-031).
   */
  readonly onLexical?: (lex: LexicalResult | null) => void;
}

export interface RetrieveResult {
  readonly lex: LexicalResult | null;
  readonly dense: DenseResult | null;
  /** The lexical terms searched (the plan's, cut to `maxTerms`). */
  readonly terms: readonly LexTerm[];
  /** Engines that failed: "lexical" and/or "dense". */
  readonly degraded: readonly string[];
  /** The read budget stopped some reads: results may miss a few matches. */
  readonly partial: boolean;
  readonly reads: number;
  readonly bytes: number;
  /** Unexpected engine errors, for the caller to log. */
  readonly errors: readonly { readonly engine: string; readonly error: unknown }[];
}

/** Vector search knows nothing of negated words, so their papers are taken out here. */
function without(dense: DenseResult, excluded: ReadonlySet<number>): DenseResult {
  if (excluded.size === 0) return dense;
  const keep = (_: number, i: number): boolean => !excluded.has(dense.ids[i] as number);
  return { ...dense, ids: dense.ids.filter(keep), scores: dense.scores.filter(keep) };
}

export async function retrieve(
  base: AssetSource,
  handle: IndexHandle,
  plan: Plan,
  opts: RetrieveOptions,
): Promise<RetrieveResult> {
  const b = opts.budget;
  const source = new BudgetedSource(base, opts.limits ?? b.limits);
  const degraded = new Set<string>();
  const errors: { engine: string; error: unknown }[] = [];
  let partial = false;
  const soft =
    (engine: string) =>
    (e: unknown): null => {
      if (e instanceof ReadBudgetError) partial = true;
      else errors.push({ engine, error: e });
      degraded.add(engine);
      return null;
    };

  const terms = plan.lexTerms.slice(0, b.maxTerms);
  const guesses = plan.nameGuesses.slice(
    0,
    Math.max(0, Math.min(b.nameGuesses, b.maxTerms - terms.length)),
  );
  const packCount =
    terms.length === 0
      ? 0
      : packPaths(handle, [
          ...terms.map((t) => t.term),
          ...guesses.map((g) => g.term),
          ...plan.excludeGroups.flat(),
        ]).length;

  const lexP: Promise<LexicalResult | null> =
    terms.length === 0
      ? Promise.resolve(null)
      : searchLexical(source, handle, terms, {
          k: b.lexK,
          workBudget: b.workBudget,
          maxTails: b.maxTails,
          excludeGroups: plan.excludeGroups,
          nameGuesses: guesses,
          ...(b.nameRatio === undefined ? {} : { nameRatio: b.nameRatio }),
          ...(opts.accept ? { accept: opts.accept } : {}),
          ...(opts.accumulator ? { accumulator: opts.accumulator } : {}),
        }).catch(soft("lexical"));
  if (opts.onLexical !== undefined) {
    const notify = opts.onLexical;
    void lexP.then((lex) => notify(lex));
  }

  const denseP: Promise<DenseResult | null> = (async () => {
    const vector = await opts.vector;
    if (vector === null) return null;
    const centroids = await opts.centroids();
    return searchDense(source, handle, centroids, vector, {
      top: b.denseTop,
      maxReads: Math.max(0, b.waveReads - packCount),
      maxBytes: b.denseBytes,
      ...(b.denseProbes === undefined ? {} : { maxProbes: b.denseProbes }),
      ...(b.denseSlack === undefined ? {} : { slack: b.denseSlack }),
      ...(opts.accept ? { accept: opts.accept } : {}),
    });
  })().catch(soft("dense"));

  const [lex, dense] = await Promise.all([lexP, denseP]);
  return {
    lex,
    dense: dense === null || lex === null ? dense : without(dense, lex.excluded),
    terms,
    degraded: [...degraded],
    partial,
    reads: source.reads,
    bytes: source.bytes,
    errors,
  };
}
