/**
 * arXiv query API client (ADR-040): new computer-science and machine-learning preprints, newest
 * submission first. The Atom feed is read with plain string searches: a page must fit, with
 * the rest of the run, in the 10 ms of CPU a scheduled Worker gets on the free plan.
 */
import { normalizeArxiv, normalizeDoi } from "@rpde/index-format";

export const ARXIV_API = "https://export.arxiv.org/api/query";
/** Papers per request. 25 is about 60 KB of XML. */
export const PAGE_SIZE = 25;
export const FETCH_TIMEOUT_MS = 45_000;
const USER_AGENT = "rpde-ingest/1.0";

export interface ArxivPaper {
  readonly arxivId: string;
  readonly doi: string | null;
  readonly title: string;
  readonly abstract: string;
  readonly authors: readonly string[];
  /** First submission, `YYYY-MM-DD`. */
  readonly published: string;
  readonly updated: string;
  /** Archive of the primary category: `cs`, `stat`, `math`… */
  readonly archive: string;
}

export interface ArxivPage {
  readonly total: number;
  /** Entries in the feed, including those not usable as papers. */
  readonly entries: number;
  readonly papers: readonly ArxivPaper[];
}

/** `2026-12-24T09:41:00.000Z` → `202612240941`, the API's date format (GMT). */
const stamp = (iso: string): string => iso.replace(/\D/g, "").slice(0, 12);

export function pageUrl(from: string, to: string, start: number): string {
  const u = new URL(ARXIV_API);
  u.searchParams.set(
    "search_query",
    `(cat:cs.* OR cat:stat.ML) AND submittedDate:[${stamp(from)} TO ${stamp(to)}]`,
  );
  u.searchParams.set("start", String(start));
  u.searchParams.set("max_results", String(PAGE_SIZE));
  // Newest first: a paper announced while a sweep runs pushes later ones down, so a page can
  // repeat papers (ignored) but never skip any.
  u.searchParams.set("sortBy", "submittedDate");
  u.searchParams.set("sortOrder", "descending");
  return u.toString();
}

const NAMED: Readonly<Record<string, string>> = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
};

function decodeEntities(s: string): string {
  if (!s.includes("&")) return s;
  return s.replace(/&(#x[0-9a-f]{1,6}|#\d{1,7}|[a-z]{2,4});/gi, (all, e: string) => {
    if (!e.startsWith("#")) return NAMED[e] ?? all;
    const hex = e[1] === "x" || e[1] === "X";
    const code = Number.parseInt(e.slice(hex ? 2 : 1), hex ? 16 : 10);
    return code > 0 && code <= 0x10ffff && !(code >= 0xd800 && code <= 0xdfff)
      ? String.fromCodePoint(code)
      : all;
  });
}

/** As the pipeline's `clean_text`, for text without markup: entities, single spaces, NFC. */
export function cleanText(s: string): string {
  return decodeEntities(s).replace(/\s+/g, " ").trim().normalize("NFC");
}

/** Text of the first `<name …>` element in `xml`, cleaned; empty when absent. */
function text(xml: string, name: string): string {
  const open = xml.indexOf(`<${name}`);
  if (open < 0) return "";
  const from = xml.indexOf(">", open) + 1;
  const to = xml.indexOf(`</${name}>`, from);
  return from === 0 || to < 0 ? "" : cleanText(xml.slice(from, to));
}

const WITHDRAWN =
  /^(this (paper|article|submission|manuscript) (has been|is|was) withdrawn|withdrawn\b)/i;

function toPaper(e: string): ArxivPaper | null {
  const id = /\/abs\/([^\s<]+)/.exec(text(e, "id"))?.[1];
  const title = text(e, "title");
  const abstract = text(e, "summary");
  const published = text(e, "published").slice(0, 10);
  if (id === undefined || title === "" || abstract === "" || WITHDRAWN.test(abstract)) return null;
  if (!/^\d{4}-\d{2}-\d{2}$/.test(published)) return null;
  const authors: string[] = [];
  for (let at = e.indexOf("<name>"); at >= 0; at = e.indexOf("<name>", at + 6)) {
    const end = e.indexOf("</name>", at);
    if (end < 0) break;
    const name = cleanText(e.slice(at + 6, end));
    if (name !== "") authors.push(name);
  }
  const doi = normalizeDoi(text(e, "arxiv:doi"));
  return {
    arxivId: normalizeArxiv(id),
    doi: doi === "" ? null : doi,
    title,
    abstract,
    authors,
    published,
    updated: text(e, "updated") || published,
    archive: /<arxiv:primary_category[^>]*\bterm="([^".]+)/.exec(e)?.[1] ?? "",
  };
}

/** Parses a feed page. Throws when the document is not a search feed (an error page). */
export function parseFeed(xml: string): ArxivPage {
  const total = /<opensearch:totalResults[^>]*>(\d+)</.exec(xml)?.[1];
  if (total === undefined) throw new Error("arxiv: not a search feed");
  const papers: ArxivPaper[] = [];
  let entries = 0;
  for (let at = xml.indexOf("<entry>"); at >= 0; at = xml.indexOf("<entry>", at)) {
    const end = xml.indexOf("</entry>", at);
    if (end < 0) throw new Error("arxiv: truncated feed");
    entries++;
    const p = toPaper(xml.slice(at, end));
    if (p !== null) papers.push(p);
    at = end;
  }
  return { total: Number(total), entries, papers };
}

export type Fetcher = (url: string, init: RequestInit) => Promise<Response>;

export async function fetchPage(
  doFetch: Fetcher,
  from: string,
  to: string,
  start: number,
): Promise<ArxivPage> {
  const res = await doFetch(pageUrl(from, to, start), {
    headers: { "user-agent": USER_AGENT },
    signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
  });
  if (!res.ok) {
    await res.body?.cancel();
    throw new Error(`arxiv: status ${res.status}`);
  }
  return parseFeed(await res.text());
}
