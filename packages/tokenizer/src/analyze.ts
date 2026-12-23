/**
 * The RPDE English analyzer (doc 04 §7.1, normative). One implementation is shared by the
 * index builder, the Worker and the browser, so index and query terms always agree.
 *
 * Pipeline per field, following the Lucene/Anserini English analyzer that produces the
 * reference BM25 results on BEIR, plus rules for scientific text:
 *   NFC → split into raw words (Unicode letters/marks/digits, joined by - . ') →
 *   possessive removal → fold (NFKD, strip accents, lowercase) → stopwords (Lucene 33) →
 *   Snowball English stemming of a-z words → compounds, acronyms, bigrams.
 *
 * Word splitting uses a Unicode-property regex, not `Intl.Segmenter`: segmenter output
 * depends on each runtime's ICU data, and the builder and the Worker must split identically.
 */
import { fold, stripPossessive } from "./normalize.js";
import { stem } from "./stem.js";
import { STOPWORDS } from "./stopwords.js";

export type TokenKind =
  /** An ordinary word: its Snowball stem, or the folded form when it is not a-z. */
  | "word"
  /** The unstemmed form of an ALL-CAPS acronym whose stem differs (`ROUGE` → `rouge`). */
  | "acronym"
  /** One part of a hyphen/dot compound (`u`, `net` of `U-Net`). */
  | "part"
  /** A compound joined without hyphens (`unet`, `gpt4`); dots are kept (`1.5b`, `e.g`). */
  | "compound"
  /** Two adjacent primary terms, `"w1 w2"`; indexed only when df ≥ 10 (builder rule). */
  | "bigram";

export interface Token {
  readonly term: string;
  readonly kind: TokenKind;
  /** UTF-16 offsets into `text.normalize("NFC")`, for highlighting. */
  readonly start: number;
  readonly end: number;
}

/** Raw words: runs of letters/marks/digits (and soft hyphens), joined by - ‐ ‑ . or ' ’ ʼ. */
const RAW_WORD =
  /[\p{L}\p{M}\p{N}\u00ad]+(?:['\u2019\u02bc\-\u2010\u2011.][\p{L}\p{M}\p{N}\u00ad]+)*/gu;
const HYPHENS = /[-\u2010\u2011]/g;
const LETTERS = /\p{L}/gu;
const ASCII_WORD = /^[a-z]+$/;
const WHITESPACE_ONLY = /^\s+$/u;

/** Tokens longer than this are dropped (base64, URLs, DNA strings); Lucene uses 255. */
export const MAX_TERM_LENGTH = 64;

// Stemming dominates build time; the cache never changes results, only speed.
const STEM_CACHE_LIMIT = 200_000;
const stemCache = new Map<string, string>();

function defaultStemTerm(word: string): string {
  if (!ASCII_WORD.test(word)) return word; // digits, non-Latin scripts: not English words
  let s = stemCache.get(word);
  if (s === undefined) {
    s = stem(word);
    if (stemCache.size >= STEM_CACHE_LIMIT) stemCache.clear();
    stemCache.set(word, s);
  }
  return s;
}

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

/** True for a word whose letters are all upper case, with at least two letters (`BERT`). */
function isAllCaps(raw: string): boolean {
  const letters = raw.match(LETTERS);
  if (letters === null || letters.length < 2) return false;
  const joined = letters.join("");
  return joined === joined.toUpperCase() && joined !== joined.toLowerCase();
}

/** `LLMs`, `CNNs`, `GPUs`: capitals plus a plural s. Snowball cannot strip that s. */
const PLURAL_ACRONYM = /^[\p{Lu}\p{N}]*\p{Lu}[\p{Lu}\p{N}]*s$/u;

/**
 * The acronym base of a raw word, or null: `BERT` → `BERT`, `LLMs` → `LLM`
 * (two or more capitals, at most one trailing lowercase s).
 */
function acronymBase(raw: string): string | null {
  if (isAllCaps(raw)) return raw;
  if (PLURAL_ACRONYM.test(raw)) {
    const base = raw.slice(0, -1);
    if (isAllCaps(base)) return base;
  }
  return null;
}

/**
 * Text that is mostly capitals (`A SURVEY OF GRAPH NEURAL NETWORKS`) carries no acronym
 * signal; treating every word as an acronym would also keep its stopwords.
 */
function isShouting(raws: readonly string[]): boolean {
  let words = 0;
  let caps = 0;
  for (const r of raws) {
    if (r.match(LETTERS) === null) continue;
    words++;
    if (isAllCaps(r)) caps++;
  }
  return words >= 4 && caps * 2 > words;
}

/**
 * Split points inside a raw word: hyphens always; a dot unless it sits between two digits
 * (a decimal such as `1.5` stays whole). Apostrophes are not split points: fold removes them.
 */
function compoundParts(raw: string): { text: string; offset: number }[] {
  const parts: { text: string; offset: number }[] = [];
  let from = 0;
  for (let i = 0; i < raw.length; i++) {
    const c = raw.charCodeAt(i);
    const hyphen = c === 0x2d || c === 0x2010 || c === 0x2011;
    const splitDot =
      c === 0x2e && !(isDigit(raw.charCodeAt(i - 1)) && isDigit(raw.charCodeAt(i + 1)));
    if (hyphen || splitDot) {
      parts.push({ text: raw.slice(from, i), offset: from });
      from = i + 1;
    }
  }
  parts.push({ text: raw.slice(from), offset: from });
  return parts;
}

function usable(term: string): boolean {
  return term.length > 0 && term.length <= MAX_TERM_LENGTH;
}

export interface AnalyzeOptions {
  /**
   * Replaces the Snowball stemmer for a-z words (ablations only: the index and the query
   * side must use the same analyzer, and production always uses the default).
   */
  readonly stemmer?: (word: string) => string;
}

/**
 * Analyze one field of text into index/query terms with offsets. Terms repeat when words
 * repeat (callers count term frequency from this list). Deterministic and total: it never
 * throws, whatever the input.
 */
export function analyze(text: string, options: AnalyzeOptions = {}): Token[] {
  const custom = options.stemmer;
  const stemTerm =
    custom === undefined
      ? defaultStemTerm
      : (w: string): string => (ASCII_WORD.test(w) ? custom(w) : w);
  const src = text.normalize("NFC");
  const matches = [...src.matchAll(RAW_WORD)];
  const shouting = isShouting(matches.map((m) => m[0]));
  const out: Token[] = [];

  let prevPrimary: string | null = null;
  let prevStart = 0;
  let prevEnd = 0;

  for (const m of matches) {
    const start = m.index;
    const raw0 = m[0];
    const raw = stripPossessive(raw0);
    const end = start + raw.length;
    const parts = compoundParts(raw);
    let primary: string | null = null;

    if (parts.length === 1) {
      const base = shouting ? null : acronymBase(raw);
      const caps = base !== null;
      const w = fold(base ?? raw);
      if (usable(w) && (caps || !STOPWORDS.has(w))) {
        primary = stemTerm(w);
        out.push({ term: primary, kind: "word", start, end });
        if (caps && w !== primary) out.push({ term: w, kind: "acronym", start, end });
      }
    } else {
      for (const p of parts) {
        const base = shouting ? null : acronymBase(p.text);
        const w = fold(base ?? p.text);
        if (!usable(w) || (base === null && STOPWORDS.has(w))) continue;
        const pStart = start + p.offset;
        const pEnd = pStart + p.text.length;
        const t = stemTerm(w);
        out.push({ term: t, kind: "part", start: pStart, end: pEnd });
        if (base !== null && w !== t) {
          out.push({ term: w, kind: "acronym", start: pStart, end: pEnd });
        }
      }
      const joined = fold(raw.replace(HYPHENS, ""));
      if (usable(joined)) {
        primary = stemTerm(joined);
        out.push({ term: primary, kind: "compound", start, end });
      }
    }

    if (primary === null) {
      prevPrimary = null; // a stopword or an unusable token breaks the bigram chain
      continue;
    }
    if (prevPrimary !== null && WHITESPACE_ONLY.test(src.slice(prevEnd, start))) {
      out.push({ term: `${prevPrimary} ${primary}`, kind: "bigram", start: prevStart, end });
    }
    prevPrimary = primary;
    prevStart = start;
    prevEnd = start + raw0.length;
  }
  return out;
}

/** Term strings only, in order, with repeats (the builder's hot path). */
export function terms(text: string): string[] {
  return analyze(text).map((t) => t.term);
}

/** Distinct query terms in first-seen order (bigrams included; the parser caps the count). */
export function analyzeQuery(query: string): string[] {
  return [...new Set(terms(query))];
}

const NAME_SUFFIXES = new Set(["jr", "sr", "ii", "iii", "iv"]);

/**
 * Fielded author term `a:{surname}` (doc 04 §7.1 step 6). Accepts `Given Surname` and
 * `Surname, Given`; skips generational suffixes; never stems. Null when nothing usable.
 */
export function authorTerm(name: string): string | null {
  const src = name.normalize("NFC").trim();
  const comma = src.indexOf(",");
  const candidates = (comma >= 0 ? src.slice(0, comma) : src).split(/\s+/u).reverse();
  for (const c of candidates) {
    const s = fold(c).replace(/[.-]/g, "");
    if (s.length === 0 || NAME_SUFFIXES.has(s)) continue;
    return s.length <= MAX_TERM_LENGTH ? `a:${s}` : null;
  }
  return null;
}

/** Fielded venue terms `v:{token}`: folded, unstemmed, no stopwords and no bare numbers. */
export function venueTerms(venue: string): string[] {
  const out = new Set<string>();
  for (const m of venue.normalize("NFC").matchAll(RAW_WORD)) {
    const w = fold(stripPossessive(m[0]).replace(HYPHENS, "")).replace(/\./g, "");
    if (!usable(w) || STOPWORDS.has(w) || /^\d+$/.test(w)) continue;
    out.add(`v:${w}`);
  }
  return [...out];
}
