/**
 * One harvest step (ADR-040): read one arXiv page and store its new papers. The papers, their
 * full-text rows, the counters and the sweep's position are written in one D1 transaction,
 * so a step that dies half-way changes nothing and the next run repeats it.
 *
 * A sweep covers a window of submission dates. The last LAG_DAYS are swept again every day,
 * because arXiv announces a paper days after its submission (weekends, moderation).
 */
import { IdMapReader, idKey, paths } from "@rpde/index-format";
import { DELTA_ID_BASE } from "@rpde/search";
import type { IndexState } from "../index-state.js";
import { type ArxivPage, type ArxivPaper, type Fetcher, fetchPage, PAGE_SIZE } from "./arxiv.js";

export const LAG_DAYS = 7;
/** A new deployment starts this far before its index was built. */
export const FIRST_SWEEP_DAYS = 28;
/** arXiv announces new papers around 00:00-01:00 UTC. */
export const SWEEP_HOUR_UTC = 2;
/**
 * After this many failures in a row on one page (12 to 24 hours of runs), move past it. A page
 * that cannot be read must not stop the job for ever, but arXiv is also down for hours at
 * times, and skipping then would lose papers.
 */
export const MAX_FAILS = 360;
const DAY_MS = 86_400_000;
const SOURCE = "arxiv";

/** Feature-store flag bits (doc 04 §6): 1 open access, 8 preprint. */
const FLAGS = 1 | 8;

/** arXiv archive → OpenAlex field name, for the field filter. */
const FIELD_OF: Readonly<Record<string, string>> = {
  cs: "Computer Science",
  stat: "Mathematics",
  math: "Mathematics",
  eess: "Engineering",
};

interface Sweep {
  readonly from: string;
  readonly to: string;
  readonly start: number;
  readonly fails: number;
}

export interface HarvestDeps {
  readonly db: D1Database;
  readonly index: IndexState;
  readonly fetch: Fetcher;
  readonly now: number;
}

export type HarvestResult =
  | { readonly did: "idle" }
  | { readonly did: "failed"; readonly error: string }
  | {
      readonly did: "page";
      readonly found: number;
      readonly added: number;
      readonly done: boolean;
    };

const iso = (ms: number): string => new Date(ms).toISOString();

/** The most recent daily start time at or before `now`. */
export function lastStart(now: number): number {
  const h = SWEEP_HOUR_UTC * 3_600_000;
  return Math.floor((now - h) / DAY_MS) * DAY_MS + h;
}

/** The next window to sweep after `watermark` (everything submitted before it was swept). */
export function nextSweep(watermark: number, now: number): Sweep | null {
  if (watermark >= lastStart(now)) return null;
  const from = Math.min(watermark, now - LAG_DAYS * DAY_MS);
  return { from: iso(from), to: iso(Math.min(from + LAG_DAYS * DAY_MS, now)), start: 0, fails: 0 };
}

export function parseSweep(s: string | null | undefined): Sweep | null {
  if (!s) return null;
  try {
    const v = JSON.parse(s) as Partial<Sweep>;
    return typeof v.from === "string" && typeof v.to === "string" && Number.isInteger(v.start)
      ? { from: v.from, to: v.to, start: v.start as number, fails: v.fails ?? 0 }
      : null;
  } catch {
    return null;
  }
}

/** The papers of a page that are neither in the base index nor already in the delta. */
async function onlyNew(d: HarvestDeps, papers: readonly ArxivPaper[]): Promise<ArxivPaper[]> {
  if (papers.length === 0) return [];
  const { handle, source } = d.index;
  const [recent, known] = await Promise.all([
    source.get(paths.recentArxiv(handle.v)),
    d.db
      .prepare(
        `SELECT arxiv_id FROM delta_papers
         WHERE arxiv_id IN (SELECT value FROM json_each(?1))`,
      )
      .bind(JSON.stringify(papers.map((p) => p.arxivId)))
      .all<{ arxiv_id: string }>(),
  ]);
  const base = recent === null ? null : new IdMapReader(recent);
  const seen = new Set(known.results.map((r) => r.arxiv_id));
  return papers.filter((p) => {
    if (seen.has(p.arxivId)) return false;
    seen.add(p.arxivId);
    return base === null || base.lookup(idKey.arxiv(p.arxivId)) < 0;
  });
}

const saveSweep = (db: D1Database, watermark: string, s: Sweep | null, now: number) =>
  db
    .prepare(
      `INSERT INTO ingest_state (source, watermark, cursor, updated_at) VALUES (?1, ?2, ?3, ?4)
       ON CONFLICT (source) DO UPDATE
         SET watermark = excluded.watermark, cursor = excluded.cursor,
             updated_at = excluded.updated_at`,
    )
    .bind(SOURCE, watermark, s === null ? null : JSON.stringify(s), iso(now));

/** Rows go in as one JSON parameter: a statement per paper would cost the CPU of 50 calls. */
function insertPapers(
  db: D1Database,
  papers: readonly ArxivPaper[],
  seq: number,
  fields: readonly string[],
): D1PreparedStatement[] {
  if (papers.length === 0) return [];
  const first = DELTA_ID_BASE + seq;
  const end = first + papers.length;
  const rows = papers.map((p, i) => {
    const field = fields.indexOf(FIELD_OF[p.archive] ?? "");
    return {
      id: first + i,
      doi: p.doi,
      arxiv: p.arxivId,
      title: p.title,
      abstract: p.abstract,
      names: p.authors.join(" "),
      authors: JSON.stringify(p.authors),
      year: Number(p.published.slice(0, 4)),
      date: p.published,
      field: field < 0 ? null : field,
      updated: p.updated,
    };
  });
  return [
    // OR IGNORE: a DOI another delta paper already has. Such a row is simply absent below.
    db
      .prepare(
        `INSERT OR IGNORE INTO delta_papers
           (id, doi, arxiv_id, title, abstract, authors, authors_json, venue_name, year, pub_date,
            field, flags, source, source_updated_at)
         SELECT value->>'id', value->>'doi', value->>'arxiv', value->>'title',
                value->>'abstract', value->>'names', value->>'authors', 'arXiv', value->>'year',
                value->>'date', value->>'field', ${FLAGS}, '${SOURCE}', value->>'updated'
         FROM json_each(?1)`,
      )
      .bind(JSON.stringify(rows)),
    db
      .prepare(
        `INSERT INTO delta_fts (rowid, title, abstract, authors)
         SELECT id, title, abstract, authors FROM delta_papers WHERE id >= ?1 AND id < ?2`,
      )
      .bind(first, end),
    db
      .prepare(
        `UPDATE delta_stats
         SET v = v + (SELECT count(*) FROM delta_papers WHERE id >= ?1 AND id < ?2)
         WHERE k = 'n_papers'`,
      )
      .bind(first, end),
    db.prepare("UPDATE delta_stats SET v = ?1 WHERE k = 'next_seq'").bind(seq + papers.length),
  ];
}

export async function harvestStep(d: HarvestDeps): Promise<HarvestResult> {
  const { db, index, now } = d;
  const [stateRow, seqRow] = await db.batch<{ watermark?: string; cursor?: string; v?: number }>([
    db.prepare("SELECT watermark, cursor FROM ingest_state WHERE source = ?1").bind(SOURCE),
    db.prepare("SELECT v FROM delta_stats WHERE k = 'next_seq'"),
  ]);
  const row = stateRow?.results[0];
  const built = Date.parse(index.handle.manifest.corpus.delta_watermark);
  const watermark = row?.watermark ?? iso(built - FIRST_SWEEP_DAYS * DAY_MS);
  const sweep = parseSweep(row?.cursor) ?? nextSweep(Date.parse(watermark), now);
  if (sweep === null) return { did: "idle" };

  let page: ArxivPage;
  try {
    page = await fetchPage(d.fetch, sweep.from, sweep.to, sweep.start);
    // The API sometimes answers 200 with no entries for a page that has some.
    if (page.entries === 0 && sweep.start < page.total) throw new Error("arxiv: empty page");
  } catch (e) {
    const skip = sweep.fails + 1 >= MAX_FAILS && sweep.start > 0;
    const next = skip
      ? { ...sweep, start: sweep.start + PAGE_SIZE, fails: 0 }
      : { ...sweep, fails: sweep.fails + 1 };
    await saveSweep(db, watermark, next, now).run();
    return { did: "failed", error: String(e) };
  }

  const fresh = await onlyNew(d, page.papers);
  const start = sweep.start + page.entries;
  const done = start >= page.total;
  await db.batch([
    ...insertPapers(db, fresh, seqRow?.results[0]?.v ?? 1, index.handle.manifest.features.fields),
    done
      ? saveSweep(db, sweep.to, null, now)
      : saveSweep(db, watermark, { ...sweep, start, fails: 0 }, now),
  ]);
  return { did: "page", found: page.entries, added: fresh.length, done };
}
