/**
 * Lexical retrieval over the base index (doc 06 §3.1, doc 04 §7.6): score-at-a-time over
 * impact-ordered postings.
 *
 *   wave A  read the packs of all query terms (deduplicated, in parallel)
 *   merge   head segments of all terms in descending impact order into the accumulator
 *   stop    when the work budget is spent, or when the remaining possible gain can no longer
 *           change which documents are in the top k (Anh & Moffat's anytime condition)
 *   wave B  read at most 2 tails, highest tail_max_impact first, only if they could still
 *           change the top k
 *
 * Negated terms (`-term`) take the first share of the tail quota: their tails are read right
 * after wave A, before the merge. When the quota cannot cover them, or the index holds only
 * part of a very common term's postings, the result says `partialExclusion`. That extra round trip happens only for a
 * negated term long enough to have a tail.
 *
 * Scores are sums of quantised BM25F impacts (global IDF, one index). After an early stop or a
 * skipped tail the top-k *set* is exact but scores inside it may be partial (anytime ranking).
 */
import { termHash, termPack } from "@rpde/codecs";
import type { AssetSource, IndexHandle } from "@rpde/index-access";
import {
  NO_TAIL,
  PackReader,
  PostingCursor,
  paths,
  TailFileReader,
  type TermEntry,
} from "@rpde/index-format";
import type { LexTerm, NameGuess, TermGroup } from "@rpde/query-parser";
import { Accumulator } from "./accumulator.js";

export interface LexicalOptions {
  readonly k?: number;
  /** Postings to decode before stopping (doc 06 §3.1). */
  readonly workBudget?: number;
  readonly maxTails?: number;
  /** Postings between early-termination checks (each check costs O(accumulated docs)). */
  readonly checkEvery?: number;
  /** Documents rejected here never enter the top k (filters, exclusions). */
  readonly accept?: (doc: number) => boolean;
  /** A document with every term of any one group is excluded (negations). Read in wave A. */
  readonly excludeGroups?: readonly TermGroup[];
  /** Words to also search as surnames, when the index has them more often as names. */
  readonly nameGuesses?: readonly NameGuess[];
  /** A word is a surname when (papers by such an author) > ratio x (papers using the word). */
  readonly nameRatio?: number;
  /** Reused between requests in one isolate; one is created when absent. */
  readonly accumulator?: Accumulator;
}

export interface LexicalResult {
  /** Best first. */
  readonly ids: Uint32Array;
  readonly scores: Float64Array;
  /** Query terms found in each result's title (same order as `ids`). */
  readonly titleHits: Uint8Array;
  /** The name guesses used, as author terms. */
  readonly names: readonly string[];
  /** Document frequency of each query term in the base index (0 when absent). */
  readonly df: ReadonlyMap<string, number>;
  /** Papers with a negated term: no other engine may bring them back. */
  readonly excluded: ReadonlySet<number>;
  readonly stats: {
    readonly postings: number;
    readonly segments: number;
    readonly packReads: number;
    readonly tailReads: number;
    readonly earlyStop: boolean;
    readonly budgetExhausted: boolean;
    readonly overflowed: boolean;
    /** Some papers with a negated term are unknown: an unread tail, or a pruned list. */
    readonly partialExclusion: boolean;
  };
}

interface TermState {
  readonly term: string;
  readonly titleOnly: boolean;
  readonly entry: TermEntry;
  cursor: PostingCursor;
  /** Impact of the segment the cursor would return next (0 when the head is exhausted). */
  next: number;
  tailRead: boolean;
}

export const DEFAULT_K = 300;
export const DEFAULT_WORK_BUDGET = 200_000;
/** Papers with the word as an author, per paper with it in the text, that make it a surname
 * (ADR-044; loosened from 1 by the tuning searches, ADR-047). */
export const DEFAULT_NAME_RATIO = 0.25;

/** The pack paths a set of terms needs: the wave A read list, deduplicated. */
export function packPaths(handle: IndexHandle, terms: readonly string[]): string[] {
  const n = handle.manifest.lexical.n_packs;
  return [...new Set(terms.map((t) => paths.pack(handle.v, termPack(t, n))))];
}

export async function searchLexical(
  source: AssetSource,
  handle: IndexHandle,
  terms: readonly LexTerm[],
  opts: LexicalOptions = {},
): Promise<LexicalResult> {
  const k = opts.k ?? DEFAULT_K;
  const budget = opts.workBudget ?? DEFAULT_WORK_BUDGET;
  const maxTails = opts.maxTails ?? 2;
  const groups = opts.excludeGroups ?? [];
  const exclude = [...new Set(groups.flat())];
  const acc = opts.accumulator ?? new Accumulator(18);
  acc.reset();

  // ---- wave A ------------------------------------------------------------------------
  const nPacks = handle.manifest.lexical.n_packs;
  const guesses = opts.nameGuesses ?? [];
  const all = [...terms.map((t) => t.term), ...guesses.map((g) => g.term), ...exclude];
  const packIds = [...new Set(all.map((t) => termPack(t, nPacks)))];
  const packs = new Map<number, PackReader>();
  await Promise.all(
    packIds.map(async (p) => {
      const bytes = await source.get(paths.pack(handle.v, p));
      if (bytes !== null) packs.set(p, new PackReader(bytes));
    }),
  );
  const lookup = (term: string): { pack: PackReader; entry: TermEntry } | null => {
    const pack = packs.get(termPack(term, nPacks));
    const entry = pack?.find(termHash(term)) ?? null;
    return pack === undefined || entry === null ? null : { pack, entry };
  };

  const df = new Map<string, number>();
  const states: TermState[] = [];
  const open = (t: LexTerm, hit: { pack: PackReader; entry: TermEntry }): void => {
    states.push({
      term: t.term,
      titleOnly: t.titleOnly,
      entry: hit.entry,
      cursor: new PostingCursor(hit.pack.head(hit.entry)),
      next: hit.entry.maxImpact,
      tailRead: false,
    });
  };
  for (const t of terms) {
    const hit = lookup(t.term);
    df.set(t.term, hit?.entry.df ?? 0);
    if (hit !== null) open(t, hit);
  }
  // A word is taken for a surname when it is common enough among authors compared with the
  // papers' text (ADR-044): "vaswani" passes, "attention" does not.
  const nameRatio = opts.nameRatio ?? DEFAULT_NAME_RATIO;
  const names: string[] = [];
  for (const g of guesses) {
    const hit = lookup(g.term);
    if (hit === null || df.has(g.term) || hit.entry.df <= nameRatio * (df.get(g.word) ?? Infinity))
      continue;
    open({ term: g.term, titleOnly: false }, hit);
    names.push(g.term);
  }
  const docsOf = new Map<string, Set<number>>();
  const addAll = (term: string, list: Uint8Array): void => {
    const docs = docsOf.get(term) ?? new Set<number>();
    docsOf.set(term, docs);
    const c = new PostingCursor(list);
    while (c.next()) for (let i = 0; i < c.count; i++) docs.add(c.docs[i] as number);
  };
  const excludeTails: { term: string; entry: TermEntry }[] = [];
  for (const term of exclude) {
    const hit = lookup(term);
    if (hit === null) continue;
    addAll(term, hit.pack.head(hit.entry));
    if (hit.entry.tailFile !== NO_TAIL) excludeTails.push({ term, entry: hit.entry });
  }
  let tailReads = 0;
  const readableExcl = excludeTails.slice(0, maxTails);
  let partialExclusion = readableExcl.length < excludeTails.length;
  const exclBytes = await Promise.all(
    readableExcl.map((e) => source.get(paths.tail(handle.v, e.entry.tailFile))),
  );
  exclBytes.forEach((bytes, i) => {
    const { term, entry } = readableExcl[i] as { term: string; entry: TermEntry };
    if (bytes === null) return;
    tailReads++;
    addAll(term, new TailFileReader(bytes).list(entry.tailOff, entry.tailLen));
  });
  // The index keeps only the strongest postings of a very common term (static pruning).
  for (const [term, docs] of docsOf) {
    if (docs.size < (lookup(term)?.entry.df ?? 0)) partialExclusion = true;
  }
  const excluded = new Set<number>();
  for (const group of groups) {
    const [first, ...rest] = group.map((t) => docsOf.get(t));
    for (const d of first ?? []) if (rest.every((s) => s?.has(d))) excluded.add(d);
  }
  const tailQuota = maxTails - readableExcl.length;
  const userAccept = opts.accept;
  const accept: ((doc: number) => boolean) | undefined =
    excluded.size === 0 ? userAccept : (doc) => !excluded.has(doc) && (userAccept?.(doc) ?? true);

  // ---- merge -------------------------------------------------------------------------
  let postings = 0;
  let segments = 0;
  let earlyStop = false;
  let budgetExhausted = false;
  let sinceCheck = 0;

  /** Highest impact still unread for a term: its next head segment, else its unread tail. */
  const potential = (s: TermState): number =>
    s.next > 0 ? s.next : s.entry.tailFile !== NO_TAIL && !s.tailRead ? s.entry.tailMaxImpact : 0;

  /** kth and (k+1)th best accepted scores; both -Infinity until k+1 documents are accepted. */
  const thresholds = (): { kth: number; next: number } => {
    const r = acc.rankScores(k, accept);
    return r.next === Number.NEGATIVE_INFINITY
      ? { kth: Number.NEGATIVE_INFINITY, next: Number.NEGATIVE_INFINITY }
      : { kth: r.at, next: r.next };
  };

  const consume = (s: TermState, c: PostingCursor): void => {
    const imp = c.impact;
    for (let i = 0; i < c.count; i++) {
      const title = c.inTitle(i);
      if (s.titleOnly && !title) continue;
      acc.add(c.docs[i] as number, imp, title);
    }
    postings += c.count;
    sinceCheck += c.count;
    segments++;
  };

  // Prime each cursor on its first segment.
  for (const s of states) s.next = s.cursor.next() ? s.cursor.impact : 0;
  for (;;) {
    let best: TermState | null = null;
    for (const s of states) if (s.next > 0 && (best === null || s.next > best.next)) best = s;
    if (best === null) break;
    if (postings >= budget) {
      budgetExhausted = true;
      break;
    }
    consume(best, best.cursor);
    best.next = best.cursor.next() ? best.cursor.impact : 0;

    if (sinceCheck >= (opts.checkEvery ?? 20_000)) {
      sinceCheck = 0;
      const remaining = states.reduce((sum, s) => sum + potential(s), 0);
      // Stopping needs next + remaining <= kth <= maxScore with next >= 1: skip the full
      // pass while that is impossible (it usually is for long queries).
      if (remaining >= acc.maxScore) continue;
      const t = thresholds();
      // The top k is full and no document outside it can reach the kth score: the set is final.
      if (t.kth > Number.NEGATIVE_INFINITY && t.next + remaining <= t.kth) {
        earlyStop = true;
        break;
      }
    }
  }

  // ---- wave B: tails --------------------------------------------------------------------
  if (!earlyStop && !budgetExhausted && tailQuota > 0) {
    const t = thresholds();
    const withTails = states
      .filter((s) => s.entry.tailFile !== NO_TAIL)
      .sort((a, b) => b.entry.tailMaxImpact - a.entry.tailMaxImpact)
      .slice(0, tailQuota)
      // A tail matters if the top k is not full yet, or its best posting could push a
      // document from outside the top k past the kth score.
      .filter((s) => t.kth === Number.NEGATIVE_INFINITY || t.next + s.entry.tailMaxImpact > t.kth);
    const tails = await Promise.all(
      withTails.map(async (s) => {
        const bytes = await source.get(paths.tail(handle.v, s.entry.tailFile));
        return { s, bytes };
      }),
    );
    for (const { s, bytes } of tails) {
      if (bytes === null) continue;
      tailReads++;
      s.tailRead = true;
      const c = new PostingCursor(new TailFileReader(bytes).list(s.entry.tailOff, s.entry.tailLen));
      while (c.next()) {
        if (postings >= budget) {
          budgetExhausted = true;
          break;
        }
        consume(s, c);
      }
    }
  }

  // ---- top k with title hits ------------------------------------------------------------
  // Deterministic: equal scores ordered by doc id, also at the cut-off.
  const final = acc.topK(k, accept);
  return {
    ids: final.ids,
    scores: final.scores,
    titleHits: final.titleHits,
    names,
    df,
    excluded,
    stats: {
      postings,
      segments,
      packReads: packIds.length,
      tailReads,
      earlyStop,
      budgetExhausted,
      overflowed: acc.overflowed,
      partialExclusion,
    },
  };
}
