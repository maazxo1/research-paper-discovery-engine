/**
 * `GET /v1/admin/status`: today's AI budgets, the daily harvest and the papers waiting for the
 * weekly merge (doc 07 §6). Read-only, for the operator.
 *
 * Access is a bearer token kept as the Worker secret ADMIN_TOKEN. While it is unset (or too
 * short to resist guessing) the endpoint answers 404. The token is checked before any storage
 * is read, so requests without it cost nothing but the invocation.
 */
import type { Context } from "hono";
import { budget } from "../budget.js";
import { ProblemError } from "../http/problem.js";
import { tryGetIndex } from "../index-state.js";
import { parseSweep } from "../ingest/harvest.js";

export const MIN_TOKEN_LENGTH = 32;

/** Compares digests, so neither the length nor the first wrong character shows in the timing. */
async function sameSecret(a: string, b: string): Promise<boolean> {
  const enc = new TextEncoder();
  const [x, y] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(a)),
    crypto.subtle.digest("SHA-256", enc.encode(b)),
  ]);
  return crypto.subtle.timingSafeEqual(x, y);
}

async function authorize(header: string | undefined, secret: string | undefined): Promise<void> {
  if (secret === undefined || secret.length < MIN_TOKEN_LENGTH) throw new ProblemError("not-found");
  const token = /^Bearer (\S+)$/i.exec(header ?? "")?.[1];
  if (token === undefined || !(await sameSecret(token, secret))) {
    throw new ProblemError("unauthenticated", "a valid status token is required");
  }
}

interface StatusRow {
  readonly k?: string;
  readonly v?: number;
  readonly n?: number | null;
  readonly watermark?: string;
  readonly cursor?: string | null;
  readonly updated_at?: string;
  readonly index_version?: number;
  readonly deployed_at?: string;
}

export async function getStatus(c: Context<{ Bindings: Env }>): Promise<Response> {
  await authorize(c.req.header("authorization"), c.env.ADMIN_TOKEN);
  const db = c.env.DB;
  const now = Date.now();
  // A handful of rows in all: the counters exist so that nothing here scans the papers.
  const [[count, packed, ingest, merge], budgets, index] = await Promise.all([
    db.batch<StatusRow>([
      db.prepare("SELECT v FROM delta_stats WHERE k = 'n_papers'"),
      db.prepare("SELECT sum(n) AS n FROM delta_vec_pack"),
      db.prepare("SELECT watermark, cursor, updated_at FROM ingest_state WHERE source = 'arxiv'"),
      db.prepare(
        "SELECT index_version, deployed_at FROM compaction_log ORDER BY index_version DESC LIMIT 1",
      ),
    ]),
    budget(c.env).snapshot(now),
    tryGetIndex(c.env),
  ]);
  const papers = count?.results[0]?.v ?? 0;
  const state = ingest?.results[0];
  const sweep = parseSweep(state?.cursor);
  const last = merge?.results[0];
  c.header("cache-control", "no-store");
  return c.json({
    now: new Date(now).toISOString(),
    index:
      index === null
        ? null
        : {
            version: index.handle.v,
            papers: index.handle.manifest.corpus.n_docs,
            built_at: index.handle.manifest.built_at,
          },
    budgets,
    new_papers: { waiting: papers, searchable_by_meaning: packed?.results[0]?.n ?? 0 },
    harvest: {
      paused: c.env.INGEST_PAUSED === "1",
      embedding_paused: c.env.EMBED_PAUSED === "1",
      collected_to: state?.watermark ?? null,
      last_step_at: state?.updated_at ?? null,
      /** Null when the day's collection is finished. */
      sweep:
        sweep === null
          ? null
          : { from: sweep.from, to: sweep.to, position: sweep.start, failures: sweep.fails },
    },
    last_merge:
      last === undefined ? null : { index_version: last.index_version, at: last.deployed_at },
  });
}
