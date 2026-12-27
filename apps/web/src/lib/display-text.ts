/**
 * Titles and venues as the page shows them. About 13,000 of the 1M titles are typed in capitals
 * and 16,000 venues in lower case ("neural information processing systems"). Only the display
 * changes: the index, saved papers and exact-title matching keep the text as published.
 */
import { WORD_FORMS } from "./word-forms.js";

/** Venue names hardly occur in normal titles, so the corpus does not list them. */
const FORMS = new Map(`${WORD_FORMS} ICLR ISPRS`.split(" ").map((f) => [f.toLowerCase(), f]));
/** Words a title writes small, beyond those the corpus lists. */
const SMALL = new Set(
  "a an and as at but by for from in into nor of on or over per the to upon via vs with".split(" "),
);

const WORD = /\p{L}[\p{L}\p{N}\p{M}'’]*/gu;
const isCaps = (w: string) => w === w.toUpperCase() && w !== w.toLowerCase();
const hasVowel = (w: string) => /[aeiouy]/i.test(w);
/** A capitals-only word that is an ordinary word, not an acronym. */
const isShouted = (w: string) =>
  w.length >= 4 && isCaps(w) && hasVowel(w) && !FORMS.has(w.toLowerCase());

/** The word as a title normally writes it; `first` words are never written small. */
function wordCase(w: string, first: boolean): string {
  const lower = w.toLowerCase();
  const form = SMALL.has(lower) ? lower : FORMS.get(lower);
  if (form !== undefined && !(first && form === lower)) return form;
  if (form === undefined && isCaps(w)) {
    // "CNN", "X" and "H2O" are not words to lower.
    if (w.length === 1 || /\p{N}/u.test(w) || (/^[A-Z]+$/.test(w) && !hasVowel(w))) return w;
  }
  const [c = "", ...rest] = lower;
  return c.toUpperCase() + rest.join("");
}

/** Whether a word starts the title or a part of it ("BERT: the…", "… ? The…"). */
const startsPart = (s: string, at: number) =>
  /(^|[:.?!–—]\s*|\s-\s?)["“'‘([]*$/u.test(s.slice(0, at));

function mostlyCaps(s: string): boolean {
  const cased = [...s].filter((c) => c.toLowerCase() !== c.toUpperCase());
  const upper = cased.filter((c) => c === c.toUpperCase()).length;
  if (cased.length < 8 || upper <= cased.length * 0.7) return false;
  return (s.match(WORD) ?? []).filter(isShouted).length >= 2;
}

function quieten(s: string): string {
  if (!mostlyCaps(s)) return s;
  // Words the authors did write in lower or mixed case ("mixup") are left alone.
  return s.replace(WORD, (w, at: number) => {
    // One short word in brackets is an abbreviation: "(CNN)", "(DECA)".
    const alone = s[at - 1] === "(" && s[at + w.length] === ")" && w.length <= 6;
    return isCaps(w) && !alone ? wordCase(w, startsPart(s, at)) : w;
  });
}

/** The page header that reached about 1,100 titles with the text of the PDF. */
const PAGE_HEADER =
  /^(?:(?:Published|Under review|Accepted) as an? (?:conference|workshop) paper at|Workshop track\s*-)\s*ICLR\s*\d{4}\s+(?=\S)/i;

export const displayTitle = (title: string): string =>
  quieten(title.replace(PAGE_HEADER, "")) || "Untitled";

export function displayVenue(venue: string): string {
  const words = venue.match(WORD) ?? [];
  // One lowercase word is usually how the venue writes itself ("interactions", "i-com").
  const allLower = venue === venue.toLowerCase() && words.filter((w) => w.length >= 4).length >= 2;
  if (!allLower) return quieten(venue);
  return venue.replace(WORD, (w, at: number) =>
    w.length === 1 || !hasVowel(w) ? w : wordCase(w, startsPart(venue, at)),
  );
}
