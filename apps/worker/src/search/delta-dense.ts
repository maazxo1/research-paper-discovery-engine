/**
 * Vector search over the new papers (doc 06 §3.3, ADR-040). Their sign codes live in D1 packs
 * of up to 1,024 papers; each isolate keeps decoded packs in memory and scores a query with
 * the base index's own scorer, so the scores compare directly with the base candidates'.
 *
 * Cost control: the pack list is re-read at most every 10 minutes, one request loads at most
 * two packs (newest first), and only the newest MAX_PACKS are searched.
 */
import { CODE_BYTES } from "@rpde/index-format";
import { TopK } from "@rpde/ranking";
import { CodeScorer, DELTA_ID_BASE } from "@rpde/search";
import { EMBED_MODEL } from "../embedder.js";

/** New papers one search may add to the vector list. */
export const DELTA_DENSE_TOP = 20;
export const MAX_PACKS = 12;
export const LOADS_PER_REQUEST = 2;
const TTL_MS = 10 * 60_000;
const RECORD_CHARS = 176;
const RECORD_BYTES = 4 + CODE_BYTES;

export interface ScoredIds {
  /** Provisional ids (from 2^31), best first. */
  readonly ids: number[];
  readonly scores: number[];
}

interface Pack {
  readonly n: number;
  /** Decoded records, RECORD_BYTES each. */
  readonly recs: Uint8Array;
}

let packs = new Map<number, Pack>();
/** Papers per pack according to D1, newest pack first. */
let list: { readonly packs: readonly { chunk: number; n: number }[]; readonly at: number } | null =
  null;

/** For tests, and after the start-up searches (their packs are made up). */
export function resetDeltaDense(): void {
  packs = new Map();
  list = null;
}

async function refresh(db: D1Database, now: number): Promise<void> {
  if (list === null || now - list.at >= TTL_MS) {
    const { results } = await db
      .prepare(
        `SELECT chunk, n FROM delta_vec_pack WHERE model = ?1
         ORDER BY chunk DESC LIMIT ${MAX_PACKS}`,
      )
      .bind(EMBED_MODEL)
      .all<{ chunk: number; n: number }>();
    list = { packs: results, at: now };
    // Packs removed by the weekly merge are in the base index now.
    const live = new Set(results.map((r) => r.chunk));
    packs = new Map([...packs].filter(([c]) => live.has(c)));
  }
  const stale = list.packs
    .filter((p) => packs.get(p.chunk)?.n !== p.n) // grown, or shortened by the weekly merge
    .slice(0, LOADS_PER_REQUEST);
  if (stale.length === 0) return;
  const { results } = await db
    .prepare(
      `SELECT chunk, recs FROM delta_vec_pack WHERE chunk IN (${stale.map(() => "?").join(",")})`,
    )
    .bind(...stale.map((p) => p.chunk))
    .all<{ chunk: number; recs: string }>();
  for (const r of results) {
    if (r.recs.length % RECORD_CHARS !== 0) throw new Error(`delta pack ${r.chunk}: bad length`);
    // The runtime's own decoder: ours took milliseconds for a full pack, on a cold isolate.
    const recs = Uint8Array.fromBase64(r.recs);
    packs.set(r.chunk, { n: recs.length / RECORD_BYTES, recs });
  }
}

export async function searchDeltaDense(
  db: D1Database,
  q: Float32Array,
  now: number = Date.now(),
): Promise<ScoredIds> {
  await refresh(db, now);
  if (packs.size === 0) return { ids: [], scores: [] };
  const scorer = new CodeScorer(q);
  const top = new TopK(DELTA_DENSE_TOP);
  for (const { n, recs } of packs.values()) {
    for (let i = 0, at = 0; i < n; i++, at += RECORD_BYTES) {
      const seq =
        (recs[at] as number) |
        ((recs[at + 1] as number) << 8) |
        ((recs[at + 2] as number) << 16) |
        ((recs[at + 3] as number) << 24);
      top.push(DELTA_ID_BASE + seq, scorer.score(recs, at + 4));
    }
  }
  const { ids, scores } = top.sorted();
  // Two overlapping runs may both have appended a paper: keep its first record.
  const first = Array.from(ids, (id, i) => ids.indexOf(id) === i);
  return {
    ids: Array.from(ids).filter((_, i) => first[i]),
    scores: Array.from(scores).filter((_, i) => first[i]),
  };
}

/**
 * The vector list with the new papers in their places by score. The list keeps its length:
 * a new paper enters only by beating a base candidate, as if it were in the index already.
 */
export function mergeByScore(base: ScoredIds, delta: ScoredIds): number[] {
  const out: number[] = [];
  const size = Math.max(base.ids.length, delta.ids.length);
  let b = 0;
  let d = 0;
  while (out.length < size && (b < base.ids.length || d < delta.ids.length)) {
    const sb = base.scores[b] ?? Number.NEGATIVE_INFINITY;
    const sd = delta.scores[d] ?? Number.NEGATIVE_INFINITY;
    out.push((sd > sb ? delta.ids[d++] : base.ids[b++]) as number);
  }
  return out;
}
