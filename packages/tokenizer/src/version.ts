/**
 * Analyzer version, written to the index manifest. The Worker refuses to serve an index
 * built with a different version (doc 04 §7.1), because query and index terms would
 * silently disagree. Bump it on ANY change to normalisation, splitting, stopwords,
 * stemming, compound or bigram rules; the golden snapshot test fails until you do.
 */
export const TOKENIZER_VERSION = "rpde-en-1+snowball-english-2026";
