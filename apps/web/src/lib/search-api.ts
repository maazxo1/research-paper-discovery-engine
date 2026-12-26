/**
 * The browser side of `GET /v1/search` (doc 07 §2). The Worker returns doc ids, ranks and
 * facets; base-index cards are read here from the static index (ADR-025), and only new
 * papers (`is_new`) come with an inline card.
 */

export const SORTS = ["relevance", "citations", "recent", "influential_now", "seminal"] as const;
export type Sort = (typeof SORTS)[number];
export const TYPES = ["article", "preprint", "proceedings"] as const;
export type PaperType = (typeof TYPES)[number];

export const PAGE_SIZE = 20;
/** The API pages through a pool of at most 200 results (10 pages of 20). */
export const MAX_PAGE = 10;
export const YEAR_MIN = 1900;
export const YEAR_MAX = 2100;

/** What the search page keeps in its URL. Defaults are left out, so URLs stay short. */
export interface SearchState {
  readonly q: string;
  readonly year_min?: number;
  readonly year_max?: number;
  readonly field?: readonly number[];
  readonly oa?: boolean;
  readonly type?: PaperType;
  readonly sort?: Sort;
  readonly page?: number;
  readonly explain?: boolean;
}

const int = (v: unknown, lo: number, hi: number): number | undefined => {
  const n = typeof v === "string" && v.trim() !== "" ? Number(v) : v;
  return typeof n === "number" && Number.isInteger(n) && n >= lo && n <= hi ? n : undefined;
};
const bool = (v: unknown): boolean | undefined =>
  v === true || v === "true" ? true : v === false || v === "false" ? false : undefined;
const oneOf = <T extends string>(all: readonly T[], v: unknown): T | undefined =>
  all.find((x) => x === v);

/**
 * Router `validateSearch`: accepts anything a person might type or an old link might hold,
 * and keeps only valid values, so a bad parameter never breaks the page.
 */
export function validateSearchState(raw: Record<string, unknown>): SearchState {
  const q = typeof raw.q === "string" ? raw.q.slice(0, 500) : String(raw.q ?? "");
  const fieldsRaw = Array.isArray(raw.field)
    ? raw.field
    : raw.field === undefined
      ? []
      : [raw.field];
  const field = [
    ...new Set(fieldsRaw.map((f) => int(f, 1, 255)).filter((f) => f !== undefined)),
  ].sort((a, b) => a - b);
  let year_min = int(raw.year_min, YEAR_MIN, YEAR_MAX);
  let year_max = int(raw.year_max, YEAR_MIN, YEAR_MAX);
  if (year_min !== undefined && year_max !== undefined && year_min > year_max)
    [year_min, year_max] = [year_max, year_min];
  const sort = oneOf(SORTS, raw.sort);
  const page = int(raw.page, 1, MAX_PAGE);
  const out: { -readonly [K in keyof SearchState]: SearchState[K] } = { q };
  if (year_min !== undefined) out.year_min = year_min;
  if (year_max !== undefined) out.year_max = year_max;
  if (field.length > 0) out.field = field;
  if (bool(raw.oa) === true) out.oa = true;
  const type = oneOf(TYPES, raw.type);
  if (type !== undefined) out.type = type;
  if (sort !== undefined && sort !== "relevance") out.sort = sort;
  if (page !== undefined && page > 1) out.page = page;
  if (bool(raw.explain) === true) out.explain = true;
  return out;
}

/**
 * The API query string for a page state. The mode is `standard`: learned ranker and refinement
 * when the index carries a ranker, the fused order when it does not.
 */
export function toApiQuery(s: SearchState): string {
  const p = new URLSearchParams({ q: s.q.trim(), mode: "standard", size: String(PAGE_SIZE) });
  if (s.year_min !== undefined) p.set("year_min", String(s.year_min));
  if (s.year_max !== undefined) p.set("year_max", String(s.year_max));
  for (const f of s.field ?? []) p.append("field", String(f));
  if (s.oa) p.set("oa", "true");
  if (s.type) p.set("type", s.type);
  if (s.sort) p.set("sort", s.sort);
  if (s.page) p.set("page", String(s.page));
  if (s.explain) p.set("explain", "true");
  return p.toString();
}

export interface InlineCard {
  readonly title: string;
  readonly authors: readonly string[];
  readonly n_authors: number;
  readonly venue: string;
  readonly year: number;
  readonly cites: number;
  readonly snippet: string;
  readonly is_oa: boolean;
  readonly retracted: boolean;
  readonly url: string | null;
}

export interface Explain {
  readonly pinned: boolean;
  readonly lex_rank: number | null;
  readonly dense_rank: number | null;
  readonly delta_rank: number | null;
  readonly rrf: number;
}

export interface SearchResponse {
  readonly index_version: number;
  readonly query: {
    readonly raw: string;
    readonly class: string;
    readonly terms: readonly string[];
    readonly warnings: readonly string[];
  };
  readonly degraded: readonly string[];
  readonly partial: boolean;
  readonly pool: number;
  readonly page: number;
  readonly size: number;
  readonly results: readonly {
    readonly doc: number;
    readonly is_new: boolean;
    readonly card: InlineCard | null;
    readonly explain?: Explain;
  }[];
  /** Present when a cross-encoder pass should improve the first page (doc 06 §7). */
  readonly rerank_token?: string;
  /** The docs that token reranks: the first page's index papers, in order. */
  readonly rerank_docs?: readonly number[];
  /** Deep Search is switched on for this site (doc 16). */
  readonly deep_search?: boolean;
  readonly facets: {
    readonly year: readonly (readonly [number, number])[];
    readonly field: readonly (readonly [number, number])[];
  };
  readonly stats?: {
    readonly reads: number;
    readonly bytes: number;
    readonly delta_rows_read: number;
  };
}

/** A failed search, carrying the RFC 9457 problem the Worker sent (doc 07 §1). */
export class SearchError extends Error {
  constructor(
    readonly status: number,
    readonly title: string,
    readonly detail: string | null,
  ) {
    super(detail ?? title);
    this.name = "SearchError";
  }

  /** What to tell the reader; never the raw server message for 5xx. */
  get friendly(): string {
    if (this.status === 400) return this.detail ?? "That search could not be understood.";
    if (this.status === 429)
      return "Too many searches in a short time. Wait a moment and try again.";
    if (this.status === 503) return "Search is temporarily unavailable while the index updates.";
    return "Search failed on our side. Try again in a moment.";
  }
}

/**
 * Runs a search given its API query string. `onPartial` may be called with an earlier,
 * incomplete answer (keyword results while meaning-based matching is still running).
 */
export type SearchApi = (
  query: string,
  signal?: AbortSignal,
  onPartial?: (r: SearchResponse) => void,
) => Promise<SearchResponse>;

/** The whole search on the server (`GET /v1/search`): API clients and the fallback. */
export const httpSearchApi: SearchApi = async (query, signal) => {
  const res = await fetch(`/v1/search?${query}`, {
    headers: { accept: "application/json" },
    ...(signal ? { signal } : {}),
  });
  if (res.ok) return (await res.json()) as SearchResponse;
  throw await problemOf(res);
};

/** The RFC 9457 problem a failed Worker response carries, as a SearchError. */
export async function problemOf(res: Response): Promise<SearchError> {
  let title = res.statusText || "Search failed";
  let detail: string | null = null;
  try {
    const p = (await res.json()) as { title?: unknown; detail?: unknown };
    if (typeof p.title === "string") title = p.title;
    if (typeof p.detail === "string") detail = p.detail;
  } catch {
    // Not a problem document (a proxy error page, say): keep the status text.
  }
  return new SearchError(res.status, title, detail);
}

/**
 * Plain-language notes for `degraded` values (doc 07 §2). Values that change nothing the
 * reader can see (`ltr`, `navigational`) are left out.
 */
export const DEGRADED_NOTES: Readonly<Record<string, string>> = {
  dense: "Meaning-based matching timed out, so these results match your words only.",
  dense_pending: "Showing keyword matches while meaning-based matching finishes…",
  dense_budget:
    "Meaning-based matching has reached today's free limit, so these results match your words only.",
  dense_rate:
    "Too many searches in a short time, so these results match your words only. Wait a minute for meaning-based matching.",
  lexical: "Keyword matching failed, so these results are matched by meaning only.",
  delta: "Papers added this week could not be searched.",
  delta_lexical: "Your query is very common, so papers added this week were not keyword-searched.",
  warming: "Some filters are still being checked for a few results.",
  "partial-exclusion": "Some excluded terms could not be fully applied.",
  hot_set: "Filters and sorting could not be applied to every result.",
  features: "Filters and sorting could not be applied to every result.",
};

export function degradedNotes(degraded: readonly string[], partial: boolean): string[] {
  const notes = new Set<string>();
  for (const d of degraded) {
    const n = DEGRADED_NOTES[d];
    if (n !== undefined) notes.add(n);
  }
  if (partial) notes.add("The search stopped early to stay fast, so a few matches may be missing.");
  return [...notes];
}
