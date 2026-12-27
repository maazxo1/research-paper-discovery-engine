/**
 * What a negated word or phrase excludes (doc 06 §2.1, ADR-063). The answer is a list of
 * groups of index terms: a paper is excluded when it has every term of any one group.
 *
 * The index has no positions, only words and pairs of adjacent words, and a hyphenated word is
 * one word to it. So one phrase needs up to three groups: `-"deep learning"` must also catch
 * "deep learning-based" and "deep-learning".
 */
import { analyze, type Token } from "@rpde/tokenizer";

export type TermGroup = readonly string[];

/** Distinct terms the negations of one query may look up (each may cost a pack read). */
export const MAX_EXCLUDE_TERMS = 8;

const HYPHENS = /[-‐‑]+/gu;
const inside = (a: Token, b: Token): boolean => a.start >= b.start && a.end <= b.end;

/** The terms a text must contain to contain this phrase: its pairs, and the words in no pair. */
function phraseTerms(text: string): string[] {
  const tokens = analyze(text);
  const wider = tokens.filter((t) => t.kind === "bigram" || t.kind === "compound");
  const needed = tokens.filter(
    (t) => t.kind !== "acronym" && !wider.some((w) => w !== t && inside(t, w) && !inside(w, t)),
  );
  // A compound inside a pair is covered by the pair; one that stands alone is needed itself.
  return [...new Set(needed.map((t) => t.term))];
}

/** Groups for one negated word or phrase, the most important first. Empty: nothing usable. */
export function excludeGroups(text: string): TermGroup[] {
  const words = text.trim().split(/\s+/u);
  if (words.length === 1) {
    const compound = analyze(text).filter((t) => t.kind === "compound");
    if (compound.length === 0) return analyze(text).map((t) => [t.term]);
    // `-self-supervised`: the hyphenated word, or the same words written apart.
    const apart = phraseTerms(text.replace(HYPHENS, " "));
    return [
      compound.map((t) => t.term),
      ...(apart.length > 1 || apart[0]?.includes(" ") ? [apart] : []),
    ];
  }
  const phrase = phraseTerms(text);
  // One index word left ("the model"): excluding it would remove far more than the phrase.
  if (phrase.length === 0 || (phrase.length === 1 && !phrase[0]?.includes(" "))) {
    const only = analyze(text);
    if (!only.some((t) => t.kind === "compound")) return [];
  }
  const groups = [phrase];
  // "-based" makes up 93% of the hyphenated endings in the corpus. It follows the singular
  // ("neural network-based"), and changes the index term only when the phrase ends in a pair.
  if (phrase.at(-1)?.includes(" ")) {
    groups.push(phraseTerms(`${text.trim().replace(/([^isu])s$/iu, "$1")}-based`));
  }
  if (words.length === 2) {
    const joined = analyze(words.join("-")).filter((t) => t.kind === "compound");
    if (joined.length === 1) groups.push(joined.map((t) => t.term));
  }
  return groups;
}

/**
 * Keeps as many groups as fit in MAX_EXCLUDE_TERMS: the plain form of every negation before
 * the other spellings of any. `dropped` says whether a negation was left out altogether.
 */
export function capGroups(negations: readonly (readonly TermGroup[])[]): {
  groups: TermGroup[];
  dropped: boolean;
} {
  const groups: TermGroup[] = [];
  const terms = new Set<string>();
  const seen = new Set<string>();
  let dropped = false;
  const take = (g: TermGroup): boolean => {
    const id = g.join("\n");
    if (seen.has(id)) return true;
    const added = g.filter((t) => !terms.has(t));
    if (terms.size + added.length > MAX_EXCLUDE_TERMS) return false;
    for (const t of added) terms.add(t);
    seen.add(id);
    groups.push(g);
    return true;
  };
  for (const n of negations) if (n[0] !== undefined && !take(n[0])) dropped = true;
  for (const n of negations) for (const g of n.slice(1)) take(g);
  return { groups, dropped };
}

/**
 * Whether a text contains everything in some group. For the title and snippet on screen: the
 * index keeps only the strongest 20,000 papers of a very common term, so its exclusions can
 * miss some (doc 04 §7.6).
 */
export function containsGroup(text: string, groups: readonly TermGroup[]): boolean {
  if (groups.length === 0) return false;
  const has = new Set(analyze(text).map((t) => t.term));
  return groups.some((g) => g.every((t) => has.has(t)));
}
