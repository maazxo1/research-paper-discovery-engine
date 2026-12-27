/**
 * Exact titles go first (ADR-044). Someone who types a paper's whole title wants that paper,
 * but a survey of it ("Deep Residual Learning for Image Recognition: A Survey") matches the
 * same words and can outrank it. This compares whole titles over rows already loaded for the
 * page, so it costs no index read.
 */

/** Shorter queries are usually topics ("attention"), even when some paper has that title. */
export const MIN_TITLE_WORDS = 3;

const NOT_WORD = /[^\p{L}\p{N}]+/gu;
const MARKS = /\p{M}+/gu;

/** Case, accents, punctuation and spacing do not count. */
export function titleKey(s: string): string {
  return s.normalize("NFKD").replace(MARKS, "").toLowerCase().replace(NOT_WORD, " ").trim();
}

/**
 * The rows with every exact title match moved to the front, order kept otherwise. Returns
 * `rows` itself when nothing moves. `titleOf` may return null for a row still loading.
 */
export function promoteExactTitle<T>(
  query: string,
  rows: readonly T[],
  titleOf: (row: T) => string | null,
): readonly T[] {
  const want = titleKey(query);
  if (want.split(" ").length < MIN_TITLE_WORDS) return rows;
  const exact: T[] = [];
  const rest: T[] = [];
  for (const r of rows) {
    const t = titleOf(r);
    (t !== null && titleKey(t) === want ? exact : rest).push(r);
  }
  if (exact.length === 0 || exact.every((r, i) => r === rows[i])) return rows;
  return [...exact, ...rest];
}
