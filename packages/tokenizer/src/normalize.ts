/**
 * Character normalisation (doc 04 §7.1 step 1). Pure functions with no runtime-specific
 * dependency: the builder (Node), the Worker (workerd) and the browser must agree exactly.
 */

/**
 * Combining diacritical marks (U+0300–U+036F): the accents of Latin, Greek and Cyrillic.
 * Only these are stripped. Marks of other scripts (Devanagari vowel signs, for example)
 * carry meaning and are kept, unlike a blanket `\p{M}` removal.
 */
const DIACRITICS = /[\u0300-\u036f]/g;

/** Soft hyphen (PDF line-break artefact) and apostrophes are removed inside a word. */
const IGNORABLE = /[\u00ad'\u2019\u02bc]/g;

/** Anything left that is not a letter, mark or digit (from NFKD expansions such as ½ → 1⁄2). */
const NON_WORD = /[^\p{L}\p{M}\p{N}.-]/gu;

/**
 * Fold one raw word: NFKD (compatibility: ligatures, full-width, math alphanumerics,
 * superscripts) → strip diacritics → lowercase → NFC. Apostrophes are removed so that
 * `don't` and `dont` meet. Idempotent: `fold(fold(x)) === fold(x)`.
 */
export function fold(word: string): string {
  return word
    .normalize("NFKD")
    .replace(DIACRITICS, "")
    .toLowerCase()
    .replace(IGNORABLE, "")
    .replace(NON_WORD, "")
    .normalize("NFC");
}

/** Drop an English possessive (`BERT's`, `BERT’s` → `BERT`) before folding, like Lucene. */
export function stripPossessive(word: string): string {
  const n = word.length;
  if (n > 2) {
    const a = word.charCodeAt(n - 2);
    const s = word.charCodeAt(n - 1);
    if ((s === 0x73 || s === 0x53) && (a === 0x27 || a === 0x2019 || a === 0x02bc)) {
      return word.slice(0, n - 2);
    }
  }
  return word;
}
