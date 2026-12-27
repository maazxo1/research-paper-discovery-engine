/**
 * Papers a library's owner may want next (ADR-057): the similar-paper lists of the recently
 * saved papers, added up. A list per paper keeps separate interests apart, where one average
 * vector would point between them. Costs no AI and no server request.
 */
import { type PaperReader, type PaperSummary, summarize } from "@rpde/index-access";

export const SEEDS = 20;
export const SUGGESTIONS = 12;
/** Cards read at a time, and how often: more than shown, to replace saved and retracted papers. */
const BATCH = 18;
const ROUNDS = 3;

export interface Suggestion {
  readonly paper: PaperSummary;
  /** The saved papers it is similar to, the closest first. */
  readonly because: readonly string[];
}

interface Candidate {
  readonly doc: number;
  readonly score: number;
  readonly because: readonly string[];
}

/** Adds up the lists. Ties: named by more saved papers first, then the lower doc id. */
export function combineSimilar(
  lists: readonly {
    readonly key: string;
    readonly doc: number;
    readonly similar: readonly { readonly doc: number; readonly score: number }[];
  }[],
): Candidate[] {
  const seeds = new Set(lists.map((l) => l.doc));
  const from = new Map<number, { key: string; score: number }[]>();
  for (const l of lists) {
    for (const s of l.similar) {
      if (seeds.has(s.doc)) continue;
      const have = from.get(s.doc);
      if (have === undefined) from.set(s.doc, [{ key: l.key, score: s.score }]);
      else have.push({ key: l.key, score: s.score });
    }
  }
  return [...from]
    .map(([doc, xs]) => ({
      doc,
      score: xs.reduce((a, x) => a + x.score, 0),
      because: xs.sort((a, b) => b.score - a.score).map((x) => x.key),
    }))
    .sort((a, b) => b.score - a.score || b.because.length - a.because.length || a.doc - b.doc);
}

/** What each paper already placed for the same saved paper takes off the next one's score. */
const REPEAT = 0.8;

/**
 * Orders the best `n` so that no saved paper fills the list: each time the best remaining one
 * is taken, after a discount for papers placed before it for the same (closest) saved paper.
 */
export function balance(ranked: readonly Candidate[], n: number): Candidate[] {
  const left = [...ranked];
  const placed = new Map<string, number>();
  const out: Candidate[] = [];
  while (out.length < n && left.length > 0) {
    let best = 0;
    let bestScore = Number.NEGATIVE_INFINITY;
    for (const [i, c] of left.entries()) {
      const score = c.score * REPEAT ** (placed.get(c.because[0] as string) ?? 0);
      if (score > bestScore) {
        best = i;
        bestScore = score;
      }
    }
    const [c] = left.splice(best, 1) as [Candidate];
    placed.set(c.because[0] as string, (placed.get(c.because[0] as string) ?? 0) + 1);
    out.push(c);
  }
  return out;
}

/** `keys`: the saved papers, newest first. A paper that cannot be read is left out. */
export async function suggestPapers(
  reader: Pick<PaperReader, "similarTo" | "cardsOf">,
  keys: readonly string[],
): Promise<Suggestion[]> {
  const saved = new Set(keys);
  const read = await Promise.allSettled(keys.slice(0, SEEDS).map((k) => reader.similarTo(k)));
  const lists = read.flatMap((r, i) =>
    r.status === "fulfilled" && r.value !== null ? [{ key: keys[i] as string, ...r.value }] : [],
  );
  if (lists.length === 0 && read.some((r) => r.status === "rejected")) {
    throw new Error("the similar papers could not be read");
  }
  const ranked = balance(combineSimilar(lists), ROUNDS * BATCH);
  const out: Suggestion[] = [];
  // Saved papers beyond the seeds are only recognised by their card: read on until enough are new.
  for (let round = 0; round < ROUNDS && out.length < SUGGESTIONS; round++) {
    const batch = ranked.slice(round * BATCH, (round + 1) * BATCH);
    if (batch.length === 0) break;
    const { cards } = await reader.cardsOf(batch.map((c) => c.doc));
    for (const c of batch) {
      const card = cards.get(c.doc);
      if (card === undefined) continue;
      const paper = summarize(card);
      if (!paper.retracted && !saved.has(paper.key)) out.push({ paper, because: c.because });
    }
  }
  return out.slice(0, SUGGESTIONS);
}
