/**
 * Stopword list v1 (doc 04 §7.1 step 3): Lucene's `EnglishAnalyzer.ENGLISH_STOP_WORDS_SET`,
 * the 33-word list used by Anserini's English analyzer for the reference BM25 runs on BEIR.
 * Deliberately short: aggressive lists (SMART, 571 words) remove words such as `system`
 * or `information` that carry meaning in scientific text. Changing this list changes the
 * index, so it requires a TOKENIZER_VERSION bump.
 */
export const STOPWORDS: ReadonlySet<string> = new Set([
  "a",
  "an",
  "and",
  "are",
  "as",
  "at",
  "be",
  "but",
  "by",
  "for",
  "if",
  "in",
  "into",
  "is",
  "it",
  "no",
  "not",
  "of",
  "on",
  "or",
  "such",
  "that",
  "the",
  "their",
  "then",
  "there",
  "these",
  "they",
  "this",
  "to",
  "was",
  "will",
  "with",
]);
