/** BibTeX and RIS files from saved papers. Pure text; the page offers it as a download. */
import { displayVenue } from "../display-text.js";
import type { SavedPaper } from "./library.js";

/** The index does not store a publication type, so it is read off the venue's name. */
const CONFERENCE = /\b(proceedings|conference|symposium|workshop|meeting)\b/i;
type Kind = "conference" | "journal" | "other";
function kindOf(p: SavedPaper): Kind {
  const v = p.info.venue;
  if (v === "" || /^arxiv\b/i.test(v)) return "other";
  return CONFERENCE.test(v) ? "conference" : "journal";
}

const oneLine = (s: string) => s.replace(/\s+/g, " ").trim();

const TEX: Record<string, string> = {
  "\\": "\\textbackslash{}",
  "{": "\\{",
  "}": "\\}",
  $: "\\$",
  "&": "\\&",
  "%": "\\%",
  "#": "\\#",
  _: "\\_",
  "^": "\\textasciicircum{}",
  "~": "\\textasciitilde{}",
};
const tex = (s: string) => oneLine(s).replace(/[\\{}$&%#_^~]/g, (c) => TEX[c] as string);

/** For fields that are read as they are (doi, eprint, url): braces would end the field. */
const verbatim = (s: string) =>
  oneLine(s).replace(/[{}\\ ]/g, (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`);

const ascii = (s: string) =>
  s
    .normalize("NFKD")
    .replace(/[^A-Za-z0-9 ]/g, "")
    .toLowerCase();

const surname = (name: string) => oneLine(name).split(" ").at(-1) ?? "";

const SKIP = new Set(["a", "an", "the", "on", "of", "for", "in", "to", "and", "with", "towards"]);

function citeKey(p: SavedPaper): string {
  const first = ascii(surname(p.info.authors[0] ?? "")) || "anon";
  const word = ascii(p.info.title.replace(/[-–—/:]/g, " "))
    .split(" ")
    .find((w) => w !== "" && !SKIP.has(w));
  return `${first}${p.info.year ?? ""}${word ?? ""}`;
}

/** a, b, …, z, aa, ab, … */
function letters(n: number): string {
  let s = "";
  for (let k = n + 1; k > 0; k = Math.floor((k - 1) / 26)) {
    s = String.fromCharCode(97 + ((k - 1) % 26)) + s;
  }
  return s;
}

/** One distinct key per paper, the same for the same list. */
function citeKeys(papers: readonly SavedPaper[]): string[] {
  const taken = new Set<string>();
  return papers.map((p) => {
    const base = citeKey(p);
    let k = base;
    for (let n = 0; taken.has(k); n++) k = base + letters(n);
    taken.add(k);
    return k;
  });
}

const paperUrl = (p: SavedPaper): string | null => {
  const ids = p.info.ids;
  if (ids?.doi) return `https://doi.org/${ids.doi}`;
  if (ids?.arxiv) return `https://arxiv.org/abs/${ids.arxiv}`;
  const oa = /^(?:oa:)?(W\d+)$/.exec(p.key);
  return oa ? `https://openalex.org/${oa[1]}` : null;
};

export function toBibtex(papers: readonly SavedPaper[]): string {
  const keys = citeKeys(papers);
  return papers
    .map((p, i) => {
      const { info } = p;
      const kind = kindOf(p);
      const type = { conference: "inproceedings", journal: "article", other: "misc" }[kind];
      // " and " separates authors, and a comma would swap a name's parts: braces keep it whole.
      const names = info.authors.map((a) => (/,|\band\b/i.test(a) ? `{${tex(a)}}` : tex(a)));
      if (info.nAuthors > info.authors.length && names.length > 0) names.push("others");
      const url = paperUrl(p);
      const fields: (readonly [string, string | null])[] = [
        ["title", `{${tex(info.title)}}`],
        ["author", names.length > 0 ? names.join(" and ") : null],
        ["booktitle", kind === "conference" ? tex(displayVenue(info.venue)) : null],
        ["journal", kind === "journal" ? tex(displayVenue(info.venue)) : null],
        ["year", info.year === null ? null : String(info.year)],
        ["doi", info.ids?.doi ? verbatim(info.ids.doi) : null],
        ["eprint", info.ids?.arxiv ? verbatim(info.ids.arxiv) : null],
        ["archiveprefix", info.ids?.arxiv ? "arXiv" : null],
        ["url", url === null ? null : verbatim(url)],
      ];
      const body = fields.flatMap(([k, v]) => (v === null ? [] : [`  ${k} = {${v}}`]));
      return `@${type}{${keys[i]},\n${body.join(",\n")}\n}\n`;
    })
    .join("\n");
}

/** "Ada B. Lovelace" → "Lovelace, Ada B."; names already in that form, and single words, stay. */
function risName(name: string): string {
  const n = oneLine(name);
  const at = n.lastIndexOf(" ");
  return at < 0 || n.includes(",") ? n : `${n.slice(at + 1)}, ${n.slice(0, at)}`;
}

export function toRis(papers: readonly SavedPaper[]): string {
  return papers
    .map((p) => {
      const { info } = p;
      const kind = kindOf(p);
      const date = info.ids?.pubDate ?? null;
      const lines: (readonly [string, string | null])[] = [
        ["TY", { conference: "CONF", journal: "JOUR", other: "GEN" }[kind]],
        ["TI", oneLine(info.title)],
        ...info.authors.map((a) => ["AU", risName(a)] as const),
        ["T2", oneLine(displayVenue(info.venue)) || null],
        ["PY", info.year === null ? null : String(info.year)],
        ["DA", date === null ? null : date.replaceAll("-", "/")],
        ["DO", info.ids?.doi ? oneLine(info.ids.doi) : null],
        ["UR", paperUrl(p)],
        ["N1", oneLine(p.note) || null],
      ];
      const body = lines.flatMap(([k, v]) => (v === null ? [] : [`${k}  - ${v}\r\n`]));
      return `${body.join("")}ER  - \r\n`;
    })
    .join("\r\n");
}
