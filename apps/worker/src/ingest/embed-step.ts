/**
 * One embedding step (ADR-040): embed the oldest papers that have no vector yet, charged to
 * the `embed_delta` budget. The vectors and the search-time sign codes are written in one
 * transaction, so the two never disagree.
 */
import { binarize, encodeBase64, encodeVectorB64 } from "@rpde/codecs";
import { DELTA_ID_BASE } from "@rpde/search";
import { reportedNeurons } from "../ai/call.js";
import { logModelFailure } from "../ai/models.js";
import type { BudgetDO } from "../budget.js";
import { documentReserve, EMBED_DIM, EMBED_MODEL } from "../embedder.js";

/** Papers per call: about 170 KB of JSON comes back, which is most of the step's CPU. */
export const EMBED_BATCH = 8;
export const PACK_IDS = 1024;
const CODE_BYTES = EMBED_DIM / 8;

export interface EmbedDeps {
  readonly db: D1Database;
  readonly budget: Pick<DurableObjectStub<BudgetDO>, "reserve" | "reconcile">;
  /** Workers AI in production: vectors in input order, and the response for its cost. */
  readonly run: (documents: string[]) => Promise<unknown>;
}

export type EmbedStepResult =
  | { readonly did: "idle" }
  | { readonly did: "budget" }
  | { readonly did: "embedded"; readonly papers: number; readonly neurons: number };

/** The text the base corpus was embedded from (pipeline `Paper.embed_text`). */
export const embedText = (title: string, abstract: string | null): string =>
  abstract ? `${title}. ${abstract}` : title;

/** One pack record: base64 of u32 LE (id − 2^31) + the 1,024 sign bits (doc 04 §13). */
export function packRecord(id: number, v: ArrayLike<number>): string {
  const rec = new Uint8Array(4 + CODE_BYTES);
  const words = new Uint32Array(1 + CODE_BYTES / 4);
  words[0] = id - DELTA_ID_BASE;
  binarize(v, words, 1);
  const view = new DataView(rec.buffer);
  for (let i = 0; i < words.length; i++) view.setUint32(4 * i, words[i] as number, true);
  return encodeBase64(rec);
}

function vectorsOf(out: unknown, n: number): number[][] {
  const data = (out as { data?: unknown } | null)?.data;
  const ok =
    Array.isArray(data) &&
    data.length === n &&
    data.every((v) => Array.isArray(v) && v.length === EMBED_DIM && v.every(Number.isFinite));
  if (!ok) throw new Error("embed: unexpected response");
  return data as number[][];
}

export async function embedStep(d: EmbedDeps): Promise<EmbedStepResult> {
  const { results } = await d.db
    .prepare(
      `SELECT id, title, abstract FROM delta_papers WHERE vec IS NULL
       ORDER BY id LIMIT ${EMBED_BATCH}`,
    )
    .all<{ id: number; title: string; abstract: string | null }>();
  if (results.length === 0) return { did: "idle" };
  const texts = results.map((r) => embedText(r.title, r.abstract));
  const estimate = documentReserve(texts);
  const r = await d.budget.reserve("embed_delta", estimate);
  if (!r.ok) return { did: "budget" };

  let out: unknown;
  try {
    out = await d.run(texts);
  } catch (e) {
    logModelFailure(EMBED_MODEL, e);
    await d.budget.reconcile(r.bucket, r.day, estimate, 0);
    throw e;
  }
  const neurons = reportedNeurons(out) ?? estimate;
  await d.budget.reconcile(r.bucket, r.day, estimate, neurons);
  const vectors = vectorsOf(out, texts.length);

  const packs = new Map<number, string[]>();
  const rows = results.map((p, i) => {
    const v = vectors[i] as number[];
    const chunk = Math.floor((p.id - DELTA_ID_BASE) / PACK_IDS);
    const recs = packs.get(chunk) ?? [];
    recs.push(packRecord(p.id, v));
    packs.set(chunk, recs);
    return { id: p.id, vec: encodeVectorB64(v) };
  });
  await d.db.batch([
    d.db
      .prepare(
        `UPDATE delta_papers SET vec = j.value->>'vec', embed_model = ?2
         FROM json_each(?1) AS j WHERE delta_papers.id = j.value->>'id'`,
      )
      .bind(JSON.stringify(rows), EMBED_MODEL),
    ...[...packs].map(([chunk, recs]) =>
      d.db
        .prepare(
          `INSERT INTO delta_vec_pack (chunk, n, model, recs) VALUES (?1, ?2, ?3, ?4)
           ON CONFLICT (chunk) DO UPDATE SET n = n + excluded.n, recs = recs || excluded.recs`,
        )
        .bind(chunk, recs.length, EMBED_MODEL, recs.join("")),
    ),
  ]);
  return { did: "embedded", papers: rows.length, neurons };
}
