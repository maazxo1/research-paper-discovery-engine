/**
 * Delta segment lexical search (doc 06 §3.3, ADR-022): papers ingested since the last base
 * build live in D1. Ranking reads only ids: FTS5 MATCH joined to the paper rows, filtered in
 * SQL, top 50 by bm25. The cards are read afterwards, for the few new papers on the page shown.
 * Receiving 50 abstracts per search cost more CPU on Cloudflare than ranking did (ADR-050).
 * Read-budget controls:
 * - no query at all while the delta is empty (the count is one row, cached per isolate);
 * - the match guard: estimated matches = Σ df_base(t) / N_base × N_delta. Above 150, only the new
 *   papers the vector side found are checked for the query's words (ADR-054). That reads a few
 *   dozen rows however large the delta is; without such papers the query is skipped
 *   (`degraded: ["delta_lexical"]`);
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
  /** The new papers that pass the filter; for a keyword search best first. */
  readonly ids: number[];
  /** Of `ids`, the papers that contain every word of the query (keyword search only). */
  readonly full: ReadonlySet<number>;
  /** Why no query ran, when none did. */
  readonly skipped?: "empty" | "no-terms" | "guard";
  readonly rowsRead: number;
}

/**
 * The database when searches include new papers, else null (`DELTA_SEARCH_ENABLED=1`, ADR-050).
 * Collecting them (the cron) does not depend on this.
 */
export function newPapersDb(env: Env): D1Database | null {
  return env.DELTA_SEARCH_ENABLED === "1" ? env.DB : null;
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

/** For tests, and after the start-up searches (their count is made up). */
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

interface IdRow {
  id: number;
  field: number | null;
  subfield: number | null;
  full?: number;
}

interface CardRow {
  id: number;
  title: string;
  /** The start of the abstract: enough for the snippet, cut in SQL. */
  opening: string | null;
  authors_json: string;
  venue_name: string | null;
  year: number | null;
  flags: number;
  doi: string | null;
  arxiv_id: string | null;
  openalex_id: number | null;
}

export async function searchDelta(
  db: D1Database,
  plan: Plan,
  df: ReadonlyMap<string, number>,
  nBase: number,
  f: DocFilter,
  /** New papers near the query vector (`delta-dense.ts`). */
  near: readonly number[] = [],
): Promise<DeltaResult> {
  const none = (skipped: NonNullable<DeltaResult["skipped"]>): DeltaResult => ({
    ids: [],
    full: new Set(),
    skipped,
    rowsRead: 0,
  });
  if (plan.fts === null) return none("no-terms");
  const nDelta = await deltaCount(db);
  if (nDelta === 0) return none("empty");
  if (estimateMatches(df, nBase, nDelta) > MATCH_GUARD) {
    if (near.length === 0) return none("guard");
    // Every word of a common query is weak evidence: `full` stays empty, so these papers also
    // need a place in the merged vector list.
    return readIds(
      db,
      `SELECT p.id, p.field, p.subfield
       FROM json_each(?1) j
       JOIN delta_fts ON delta_fts.rowid = j.value
       JOIN delta_papers p ON p.id = j.value
       WHERE delta_fts MATCH ?7 AND ${FILTER_SQL}
       ORDER BY bm25(delta_fts, 3.0, 1.0, 0.5)`,
      JSON.stringify(near),
      f,
      [plan.ftsAll],
    );
  }

  return readIds(
    db,
    `SELECT p.id, p.field, p.subfield,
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

/** Which of the given new papers (vector candidates) pass the filter, any order. */
export async function filterDelta(
  db: D1Database,
  ids: readonly number[],
  f: DocFilter,
): Promise<DeltaResult> {
  if (ids.length === 0) return { ids: [], full: new Set(), rowsRead: 0 };
  return readIds(
    db,
    `SELECT p.id, p.field, p.subfield FROM delta_papers p
     WHERE p.id IN (SELECT value FROM json_each(?1)) AND ${FILTER_SQL}`,
    JSON.stringify(ids),
    f,
  );
}

/** Flags in delta_papers use the feature-store bits (doc 04 §13): 1 OA, 2 retracted, 8 preprint. */
const FILTER_SQL = `(?2 IS NULL OR p.year >= ?2) AND (?3 IS NULL OR p.year <= ?3)
  AND (?4 = 0 OR (p.flags & 2) = 0)
  AND (?5 IS NULL OR ((p.flags & 1) != 0) = ?5)
  AND (?6 IS NULL OR ((p.flags & 8) != 0) = ?6)`;

/** Runs a query whose ?1 is `first`, ?2-?6 the filter and ?7… `rest`. */
async function readIds(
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
    .all<IdRow>();
  const ids: number[] = [];
  const full = new Set<number>();
  for (const r of res.results) {
    // New papers have no citation counts yet, so a citation threshold excludes them.
    if (f.minCitesLog !== undefined) continue;
    if (f.fields !== undefined && !f.fields.has(r.field ?? 0)) continue;
    if (f.subfields !== undefined && !f.subfields.has(r.subfield ?? 0)) continue;
    ids.push(r.id);
    if (r.full === 1) full.add(r.id);
  }
  return { ids, full, rowsRead: logRows(res.meta) };
}

function logRows(meta: { rows_read?: number }): number {
  const rowsRead = meta.rows_read ?? 0;
  console.log(JSON.stringify({ level: "info", msg: "delta query", rows_read: rowsRead }));
  return rowsRead;
}

function authorNames(json: string): string[] {
  try {
    const parsed = JSON.parse(json) as unknown;
    return Array.isArray(parsed)
      ? parsed.map((a) => String((a as { name?: unknown })?.name ?? a))
      : [];
  } catch {
    return [];
  }
}

/** The cards of the new papers on the page shown. */
export async function deltaCards(
  db: D1Database,
  ids: readonly number[],
): Promise<{ readonly cards: ReadonlyMap<number, DeltaCard>; readonly rowsRead: number }> {
  if (ids.length === 0) return { cards: new Map(), rowsRead: 0 };
  const res = await db
    .prepare(
      `SELECT id, title, substr(abstract, 1, ${SNIPPET_CHARS + 1}) AS opening, authors_json,
              venue_name, year, flags, doi, arxiv_id, openalex_id
       FROM delta_papers WHERE id IN (SELECT value FROM json_each(?1))`,
    )
    .bind(JSON.stringify(ids))
    .all<CardRow>();
  const cards = new Map<number, DeltaCard>();
  for (const r of res.results) {
    const authors = authorNames(r.authors_json);
    cards.set(r.id, {
      title: r.title,
      authors: authors.slice(0, MAX_CARD_AUTHORS),
      n_authors: authors.length,
      venue: r.venue_name ?? "",
      year: r.year ?? 0,
      cites: 0,
      snippet: snippet(r.opening ?? ""),
      is_oa: (r.flags & 1) !== 0,
      retracted: (r.flags & 2) !== 0,
      url: sourceUrl(r),
    });
  }
  return { cards, rowsRead: logRows(res.meta) };
}
