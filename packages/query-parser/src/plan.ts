/**
 * AST → search plan (doc 06 §2.1) and query class (§2.2). Pure and total: invalid field
 * values become warnings, never errors, so any user input yields a usable plan.
 */
import { parsePaperKey } from "@rpde/index-format";
import { analyze, authorTerm, STOPWORDS, venueTerms } from "@rpde/tokenizer";
import { type Clause, parse, type Query } from "./ast.js";
import { capGroups, excludeGroups, MAX_EXCLUDE_TERMS, type TermGroup } from "./exclude.js";

/** Lexical term cap per query: the read budget has 12 pack reads (doc 06 §9). */
export const MAX_LEX_TERMS = 12;
export const MAX_FTS_TOKENS = 16;
export const MAX_CLAUSES = 32;
/** Name guesses are made only for queries of at most this many plain words (ADR-044). */
export const MAX_NAME_QUERY_WORDS = 6;

export type QueryClass = "navigational" | "keyword" | "natural" | "author";

export interface LexTerm {
  readonly term: string;
  /** Only postings with the title bit count (`title:` clauses). */
  readonly titleOnly: boolean;
}

/** A plain word that may be a surname ("vaswani attention"). */
export interface NameGuess {
  /** The author term, `a:vaswani`. */
  readonly term: string;
  /** The same word as a text term, to compare how often each occurs. */
  readonly word: string;
}

export interface Filters {
  readonly yearMin?: number;
  readonly yearMax?: number;
  readonly type?: "article" | "preprint" | "proceedings";
}

export interface Plan {
  readonly ast: Query;
  readonly class: QueryClass;
  /** Positive lexical terms, most informative first, at most MAX_LEX_TERMS. */
  readonly lexTerms: readonly LexTerm[];
  /**
   * Plain words of a short keyword query as possible surnames, in query order. The lexical
   * engine uses one only when the index has it as an author more often than as a word, so
   * they are not part of `lexTerms` (nor of the ranker's query features).
   */
  readonly nameGuesses: readonly NameGuess[];
  /** A document containing every term of any one group is excluded (`exclude.ts`). */
  readonly excludeGroups: readonly TermGroup[];
  readonly filters: Filters;
  /** Paper keys from `cites:` / `citedby:` (resolved through the id map and graph blocks). */
  readonly cites: readonly string[];
  readonly citedBy: readonly string[];
  /** Paper keys named directly (`doi:`, `arxiv:`, `oa:`, or a bare pasted id). */
  readonly ids: readonly string[];
  /** Free text for the embedding model: operators and negations removed. */
  readonly denseText: string;
  /** Safe FTS5 MATCH expression for the delta segment, or null when there is nothing to match. */
  readonly fts: string | null;
  /** The same, requiring every word instead of any. */
  readonly ftsAll: string | null;
  /** RRF weights by query class (§2.2). */
  readonly weights: { readonly lexical: number; readonly dense: number };
  readonly warnings: readonly string[];
}

const WEIGHTS: Record<QueryClass, Plan["weights"]> = {
  navigational: { lexical: 1, dense: 0.6 },
  keyword: { lexical: 1, dense: 0.6 },
  natural: { lexical: 0.5, dense: 1 },
  author: { lexical: 1, dense: 0.3 },
};

const QUESTION =
  /^(how|what|which|why|when|where|who|whom|is|are|can|could|does|do|should|papers? (on|about)|methods? (for|to)|approach(es)? (for|to)|ways? to)\b/i;
const RAW_WORDS = /[\p{L}\p{N}]+/gu;

function parseYear(v: string): { min?: number; max?: number } | null {
  const y = (s: string): number | null => {
    if (!/^\d{4}$/.test(s)) return null;
    const n = Number(s);
    return n >= 1900 && n <= 2100 ? n : null;
  };
  let m = /^(\d{4})\.\.(\d{4})$/.exec(v);
  if (m) {
    const a = y(m[1] as string);
    const b = y(m[2] as string);
    return a !== null && b !== null && a <= b ? { min: a, max: b } : null;
  }
  m = /^([<>])(\d{4})$/.exec(v);
  if (m) {
    const a = y(m[2] as string);
    if (a === null) return null;
    return m[1] === ">" ? { min: a + 1 } : { max: a - 1 };
  }
  const a = y(v);
  return a === null ? null : { min: a, max: a };
}

const TYPES = new Set(["article", "preprint", "proceedings"]);

/** Question words are not index stopwords (that list is fixed by the index, doc 04 §7.1). */
const QUESTION_WORDS: ReadonlySet<string> = new Set(
  "what which who whose how when where why do does did can could should would from its our we i".split(
    " ",
  ),
);
const isFiller = (w: string): boolean => STOPWORDS.has(w) || QUESTION_WORDS.has(w);

/** FTS5 string literal: everything inside double quotes is literal except `"` (doubled). */
const ftsQuote = (s: string): string => `"${s.replace(/"/g, '""')}"`;
const rawWords = (s: string): string[] =>
  [...s.normalize("NFC").matchAll(RAW_WORDS)].map((m) => m[0]);

function nameGuesses(words: readonly string[], cls: QueryClass): NameGuess[] {
  if (cls !== "keyword" || words.length < 2 || words.length > MAX_NAME_QUERY_WORDS) return [];
  const out = new Map<string, NameGuess>();
  for (const w of words) {
    if (!/^\p{L}[\p{L}'’-]+$/u.test(w) || isFiller(w.toLowerCase())) continue;
    const term = authorTerm(w);
    const word = analyze(w)[0]?.term;
    if (term !== null && word !== undefined) out.set(term, { term, word });
  }
  return [...out.values()];
}

export function plan(input: string | Query): Plan {
  const ast = typeof input === "string" ? parse(input) : input;
  const warnings: string[] = [];
  let clauses: readonly Clause[] = ast.clauses;
  if (clauses.length > MAX_CLAUSES) {
    warnings.push(`only the first ${MAX_CLAUSES} clauses are used`);
    clauses = clauses.slice(0, MAX_CLAUSES);
  }

  const lex = new Map<string, LexTerm>();
  const addLex = (term: string, titleOnly: boolean) => {
    const prev = lex.get(term);
    // A term asked for both anywhere and in the title counts anywhere.
    if (prev === undefined || (prev.titleOnly && !titleOnly)) lex.set(term, { term, titleOnly });
  };
  const exclude: TermGroup[][] = [];
  const dense: string[] = [];
  const ftsPos: string[] = [];
  const ftsNeg: string[] = [];
  const cites: string[] = [];
  const citedBy: string[] = [];
  const ids: string[] = [];
  let yearMin: number | undefined;
  let yearMax: number | undefined;
  let type: Filters["type"];
  let nContentWords = 0;
  let hasFreeText = false;
  let hasAuthorVenue = false;

  const textTerms = (text: string, titleOnly: boolean) => {
    for (const t of analyze(text)) {
      addLex(t.term, titleOnly);
      if (t.kind === "word" || t.kind === "acronym" || t.kind === "compound") nContentWords++;
    }
  };
  const excludeText = (text: string) => {
    const groups = excludeGroups(text);
    if (groups.length > 0) exclude.push(groups);
    else if (rawWords(text).length > 0) {
      warnings.push(`-"${text}" has only common words and is ignored`);
    }
  };
  const ftsText = (text: string, column: string | null, phrase: boolean): string[] => {
    // FTS5 indexes stopwords; a query must not require (or exclude) them. Phrases keep theirs.
    const words = rawWords(text).filter((w) => phrase || !isFiller(w.toLowerCase()));
    if (words.length === 0) return [];
    const prefix = column === null ? "" : `${column} : `;
    return phrase ? [prefix + ftsQuote(words.join(" "))] : words.map((w) => prefix + ftsQuote(w));
  };

  // Adjacent plain words are analysed together, so they form bigrams ("graph neural").
  let run: string[] = [];
  const flush = () => {
    if (run.length > 0) textTerms(run.join(" "), false);
    run = [];
  };
  for (const c of clauses) {
    if (c.kind === "term" && !c.neg) run.push(c.text);
    else flush();
    if (c.kind === "term" || c.kind === "phrase") {
      if (c.neg) excludeText(c.text);
      else if (c.kind === "phrase") textTerms(c.text, false);
      // A negated `self-supervised` is one phrase, not two words to exclude.
      (c.neg ? ftsNeg : ftsPos).push(...ftsText(c.text, null, c.neg || c.kind === "phrase"));
      if (!c.neg && rawWords(c.text).length > 0) {
        dense.push(c.text);
        hasFreeText = true;
      }
      continue;
    }
    const { field, value, neg } = c;
    switch (field) {
      case "title":
      case "abstract":
      case "topic": {
        // Abstract-only matching is not in the impact index; abstract: and topic: search all text.
        if (neg) excludeText(value);
        else textTerms(value, field === "title");
        (neg ? ftsNeg : ftsPos).push(
          ...ftsText(value, field === "topic" ? null : field, neg || c.quoted),
        );
        if (!neg) {
          dense.push(value);
          hasFreeText = true;
        }
        break;
      }
      case "author": {
        const t = authorTerm(value);
        if (t === null) {
          warnings.push(`author:${value} has no usable name`);
          break;
        }
        if (neg) exclude.push([[t]]);
        else {
          addLex(t, false);
          hasAuthorVenue = true;
        }
        (neg ? ftsNeg : ftsPos).push(...ftsText(t.slice(2), "authors", false));
        break;
      }
      case "venue": {
        const ts = venueTerms(value);
        if (ts.length === 0) warnings.push(`venue:${value} has no usable words`);
        // A venue is excluded by its whole name, not by each word of it.
        if (neg && ts.length > 0) exclude.push([ts]);
        if (!neg) for (const t of ts) addLex(t, false);
        if (!neg && ts.length > 0) hasAuthorVenue = true;
        break;
      }
      case "year": {
        const r = neg ? null : parseYear(value);
        if (neg) warnings.push("year cannot be negated; ignored");
        else if (r === null)
          warnings.push(`year:${value} is not a year or range (use 2020, 2018..2022, >2019)`);
        else {
          if (r.min !== undefined) yearMin = Math.max(yearMin ?? r.min, r.min);
          if (r.max !== undefined) yearMax = Math.min(yearMax ?? r.max, r.max);
        }
        break;
      }
      case "type": {
        const v = value.toLowerCase();
        if (neg || !TYPES.has(v))
          warnings.push(`type:${value} is not supported (article, preprint, proceedings)`);
        else type = v as Filters["type"];
        break;
      }
      case "doi":
      case "arxiv":
      case "oa":
      case "cites":
      case "citedby": {
        const key =
          field === "doi" || field === "arxiv"
            ? `${field}:${value}`
            : field === "oa"
              ? `oa:${value}`
              : value;
        if (parsePaperKey(key) === null) {
          warnings.push(`${field}:${value} is not a valid paper id`);
          break;
        }
        if (neg) {
          warnings.push(`${field} cannot be negated; ignored`);
          break;
        }
        if (field === "cites") cites.push(key);
        else if (field === "citedby") citedBy.push(key);
        else ids.push(key);
        break;
      }
    }
  }
  flush();

  // A query that is only a pasted id (DOI, DOI URL, W-id) is navigational.
  const positive = clauses.filter((c) => !c.neg);
  if (ids.length === 0 && positive.length === 1 && clauses.length === 1) {
    const only = positive[0] as Clause;
    const raw = only.kind === "field" ? null : only.text.trim();
    if (raw !== null && parsePaperKey(raw) !== null && /[:/]|^W\d+$/i.test(raw)) ids.push(raw);
  }
  if (yearMin !== undefined && yearMax !== undefined && yearMin > yearMax) {
    warnings.push("the year filters exclude every year");
  }

  const denseText = dense.join(" ").replace(/\s+/gu, " ").trim();
  const cls: QueryClass =
    ids.length > 0
      ? "navigational"
      : hasAuthorVenue && !hasFreeText
        ? "author"
        : nContentWords >= 6 || QUESTION.test(denseText)
          ? "natural"
          : "keyword";

  // Most informative first: fielded and title terms, then bigrams, then longer words.
  const ranked = [...lex.values()].sort(
    (a, b) => score(b) - score(a) || (a.term < b.term ? -1 : 1),
  );
  if (dropsWords(ranked, MAX_LEX_TERMS)) warnings.push(termCapWarning(MAX_LEX_TERMS));
  const lexTerms = ranked.slice(0, MAX_LEX_TERMS);

  const excluded = capGroups(exclude);
  if (excluded.dropped) {
    warnings.push(`only the first ${MAX_EXCLUDE_TERMS} excluded terms are used`);
  }

  const pos = ftsPos.slice(0, MAX_FTS_TOKENS);
  const neg = ftsNeg.slice(0, MAX_FTS_TOKENS);
  // Any word for recall (BM25 ranks); all words to tell strong matches apart (ADR-040).
  // NOT applies to the group.
  const ftsJoin = (op: "OR" | "AND"): string | null =>
    pos.length === 0
      ? null
      : `(${pos.join(` ${op} `)})${neg.length === 0 ? "" : ` NOT (${neg.join(" OR ")})`}`;

  return {
    ast,
    class: cls,
    lexTerms,
    nameGuesses: nameGuesses(
      hasAuthorVenue ? [] : positive.flatMap((c) => (c.kind === "term" ? [c.text] : [])),
      cls,
    ),
    excludeGroups: excluded.groups,
    filters: {
      ...(yearMin !== undefined ? { yearMin } : {}),
      ...(yearMax !== undefined ? { yearMax } : {}),
      ...(type !== undefined ? { type } : {}),
    },
    cites,
    citedBy,
    ids,
    denseText,
    fts: ftsJoin("OR"),
    ftsAll: ftsJoin("AND"),
    weights: WEIGHTS[cls],
    warnings,
  };
}

/**
 * Whether cutting the ranked terms to `max` loses a word. Losing only bigrams is not worth a
 * message: every word the visitor typed is still searched.
 */
export const dropsWords = (ranked: readonly LexTerm[], max: number): boolean =>
  ranked.slice(max).some((t) => !t.term.includes(" "));

export const termCapWarning = (max: number): string =>
  `this search is long, so only its ${max} most specific terms are used`;

/**
 * Which terms fill the MAX_LEX_TERMS slots (each may cost a pack read). Explicit clauses
 * first (fielded, then title), then every plain word, longest first (a cheap proxy for
 * IDF: the parser cannot see document frequencies), then bigrams in the slots left.
 *
 * Words before bigrams: the bag of words is the BM25 query itself; a bigram only adds a
 * phrase boost to documents that already match both of its words (doc 04 §7.1). Dropping
 * a word loses recall, dropping a bigram loses a little precision. The earlier order
 * (bigrams first) let long questions spend half their slots on bigrams and cost
 * 0.15 R@20 on LitSearch (ADR-029).
 */
function score(t: LexTerm): number {
  if (t.term.startsWith("a:") || t.term.startsWith("v:")) return 400;
  const len = Math.min(t.term.length, 40);
  if (t.term.includes(" ")) return t.titleOnly ? 250 + len : len;
  return (t.titleOnly ? 300 : 100) + len;
}
