/**
 * Delta segment lexical search (doc 06 §3.3, ADR-022): papers ingested since the last base
 * build live in D1. One query: FTS5 MATCH joined to the paper rows, filtered in SQL, top 50 by
 * bm25, with the card fields the response shows inline. Read-budget controls:
 * - no query at all while the delta is empty (the count is one row, cached per isolate);
 * - the match guard: estimated matches = Σ df_base(t) / N_base × N_delta; above 150 the query is
 *   skipped (`degraded: ["delta_lexical"]`);
 * - `rows_read` of every query is logged for the daily budget alert.
 */
import type { Plan } from "@rpde/query-parser";
import type { DocFilter } from "./filters.js";

export const DELTA_LIMIT = 50;
export const MATCH_GUARD = 150;
const COUNT_TTL_MS = 10 * 60_000;
const SNIPPET_CHARS = 300;
const MAX_CARD_AUTHORS = 3;

export interface DeltaCard {
  readonly title: string;
  readonly authors: string[];
  readonly n_authors: number;
  readonly venue: string;
  readonly year: number;
  readonly cites: number;
  readonly snippet: string;
  readonly is_oa: boolean;
  readonly retracted: boolean;
  /** The paper's source page (DOI, then arXiv, then OpenAlex): it has no page here yet. */
  readonly url: string | null;
}

/** Where a new paper can be read before it reaches the static index. */
export function sourceUrl(r: {
  readonly doi: string | null;
  readonly arxiv_id: string | null;
  readonly openalex_id: number | null;
}): string | null {
  if (r.doi) return `https://doi.org/${r.doi}`;
  if (r.arxiv_id) return `https://arxiv.org/abs/${r.arxiv_id}`;
  if (r.openalex_id) return `https://openalex.org/W${r.openalex_id}`;
  return null;
}

export interface DeltaResult {
  readonly ids: number[];
  readonly cards: ReadonlyMap<number, DeltaCard>;
  /** Of `ids`, the papers that contain every word of the query (keyword search only). */
  readonly full: ReadonlySet<number>;
  /** Why no query ran, when none did. */
  readonly skipped?: "empty" | "no-terms" | "guard";
  readonly rowsRead: number;
}

let count: { n: number; at: number } | null = null;

async function deltaCount(db: D1Database): Promise<number> {
  const now = Date.now();
  if (count !== null && now - count.at < COUNT_TTL_MS) return count.n;
  const row = await db
    .prepare("SELECT v FROM delta_stats WHERE k = 'n_papers'")
    .first<{ v: number }>();
  count = { n: row?.v ?? 0, at: now };
  return count.n;
}

/** Tests only. */
export function resetDeltaCount(): void {
  count = null;
}

export function estimateMatches(
  df: ReadonlyMap<string, number>,
  nBase: number,
  nDelta: number,
): number {
  if (nBase <= 0) return 0;
  let s = 0;
  for (const v of df.values()) s += v;
  return (s / nBase) * nDelta;
}

/** Cut at a word boundary, with an ellipsis when shortened. */
export function snippet(text: string, max = SNIPPET_CHARS): string {
  if (text.length <= max) return text;
  const cut = text.slice(0, max);
  const space = cut.lastIndexOf(" ");
  return `${(space > max * 0.6 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

interface Row {
  id: number;
  title: string;
  abstract: string | null;
  authors_json: string;
  venue_name: string | null;
  year: number | null;
  field: number | null;
  subfield: number | null;
  flags: number;
  doi: string | null;
  arxiv_id: string | null;
  openalex_id: number | null;
  full?: number;
}

export async function searchDelta(
  db: D1Database,
  plan: Plan,
  df: ReadonlyMap<string, number>,
  nBase: number,
  f: DocFilter,
): Promise<DeltaResult> {
  const none = (skipped: NonNullable<DeltaResult["skipped"]>): DeltaResult => ({
    ids: [],
    cards: new Map(),
    full: new Set(),
    skipped,
    rowsRead: 0,
  });
  if (plan.fts === null) return none("no-terms");
  const nDelta = await deltaCount(db);
  if (nDelta === 0) return none("empty");
  if (estimateMatches(df, nBase, nDelta) > MATCH_GUARD) return none("guard");

  return readRows(
    db,
    `SELECT ${COLUMNS},
            p.id IN (SELECT rowid FROM delta_fts WHERE delta_fts MATCH ?7) AS full
     FROM delta_fts JOIN delta_papers p ON p.id = delta_fts.rowid
     WHERE delta_fts MATCH ?1 AND ${FILTER_SQL}
     ORDER BY bm25(delta_fts, 3.0, 1.0, 0.5)
     LIMIT ${DELTA_LIMIT}`,
    plan.fts,
    f,
    [plan.ftsAll],
  );
}

/** The cards of the given new papers that pass the filter (vector candidates), any order. */
export async function deltaCards(
  db: D1Database,
  ids: readonly number[],
  f: DocFilter,
): Promise<DeltaResult> {
  if (ids.length === 0) return { ids: [], cards: new Map(), full: new Set(), rowsRead: 0 };
  return readRows(
    db,
    `SELECT ${COLUMNS} FROM delta_papers p
     WHERE p.id IN (SELECT value FROM json_each(?1)) AND ${FILTER_SQL}`,
    JSON.stringify(ids),
    f,
  );
}

const COLUMNS = `p.id, p.title, p.abstract, p.authors_json, p.venue_name, p.year, p.field,
  p.subfield, p.flags, p.doi, p.arxiv_id, p.openalex_id`;
/** Flags in delta_papers use the feature-store bits (doc 04 §13): 1 OA, 2 retracted, 8 preprint. */
const FILTER_SQL = `(?2 IS NULL OR p.year >= ?2) AND (?3 IS NULL OR p.year <= ?3)
  AND (?4 = 0 OR (p.flags & 2) = 0)
  AND (?5 IS NULL OR ((p.flags & 1) != 0) = ?5)
  AND (?6 IS NULL OR ((p.flags & 8) != 0) = ?6)`;

/** Runs a query whose ?1 is `first`, ?2-?6 the filter and ?7… `rest`, and builds the cards. */
async function readRows(
  db: D1Database,
  sql: string,
  first: string,
  f: DocFilter,
  rest: readonly (string | null)[] = [],
): Promise<DeltaResult> {
  const res = await db
    .prepare(sql)
    .bind(
      first,
      f.yearMin ?? null,
      f.yearMax ?? null,
      f.excludeRetracted ? 1 : 0,
      f.oa === undefined ? null : f.oa ? 1 : 0,
      f.preprint === undefined ? null : f.preprint ? 1 : 0,
      ...rest,
    )
    .all<Row>();
  const rowsRead = res.meta.rows_read ?? 0;
  console.log(JSON.stringify({ level: "info", msg: "delta query", rows_read: rowsRead }));
  const cards = new Map<number, DeltaCard>();
  const ids: number[] = [];
  const full = new Set<number>();
  for (const r of res.results) {
    // New papers have no citation counts yet, so a citation threshold excludes them.
    if (f.minCitesLog !== undefined) continue;
    if (f.fields !== undefined && !f.fields.has(r.field ?? 0)) continue;
    if (f.subfields !== undefined && !f.subfields.has(r.subfield ?? 0)) continue;
    ids.push(r.id);
    if (r.full === 1) full.add(r.id);
    let authors: string[] = [];
    try {
      const parsed = JSON.parse(r.authors_json) as unknown;
      if (Array.isArray(parsed))
        authors = parsed.map((a) => String((a as { name?: unknown })?.name ?? a));
    } catch {
      authors = [];
    }
    cards.set(r.id, {
      title: r.title,
      authors: authors.slice(0, MAX_CARD_AUTHORS),
      n_authors: authors.length,
      venue: r.venue_name ?? "",
      year: r.year ?? 0,
      cites: 0,
      snippet: snippet(r.abstract ?? ""),
      is_oa: (r.flags & 1) !== 0,
      retracted: (r.flags & 2) !== 0,
      url: sourceUrl(r),
    });
  }
  return { ids, cards, full, rowsRead };
}
