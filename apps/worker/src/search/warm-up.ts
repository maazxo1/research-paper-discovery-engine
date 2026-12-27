/**
 * Sends made-up searches through the Worker's own embed and rank routes while it starts (ADR-051,
 * ADR-053). JavaScript is slow the first few times it runs: the first ranking of an isolate
 * cost several times the CPU of later ones. Start-up has its own limit (1 s) and does not
 * count against a request's 10 ms.
 *
 * The whole routes run, on the packed index and model, so what gets fast is exactly what
 * searches use. Global scope allows no I/O, timers, clock or random values, and that shapes
 * the inputs: the request is a plain object, because reading a real body counts as I/O;
 * `Response` is replaced for the duration, because the runtime refuses to create one; the
 * environment has no reranking key, because a token needs a random nonce (signing is run on
 * its own); and nothing made up stays in a cache that searches read.
 *
 * Half of the searches also include new papers, answered by a stand-in for D1.
 */
import { encodeBase64, encodeF16Array } from "@rpde/codecs";
import { CODE_BYTES } from "@rpde/index-format";
import { DELTA_ID_BASE } from "@rpde/search";
import { clearEmbedMemory } from "../embed.js";
import { EMBED_DIM } from "../embedder.js";
import { resetDeltaCount } from "./delta.js";
import { resetDeltaDense } from "./delta-dense.js";
import { hmacKey, signToken } from "./rerank-token.js";

export const WARM_UP_ROUNDS = 24;

/** Different query classes, filters and page sizes, so no path is compiled for one case only. */
const SEARCHES: readonly { readonly q: string; readonly more?: string }[] = [
  { q: "graph neural networks for molecules" },
  { q: "How do transformers handle long documents?" },
  { q: "BERT pre-training year:2018..2020" },
  { q: "vaswani attention", more: "&size=50" },
  { q: "federated learning privacy", more: "&year_min=2015&oa=true" },
  { q: "speech recognition", more: "&explain=true" },
];

/** What the app needs of a `Response`, for as long as real ones cannot be made. */
class StandInResponse {
  readonly status: number;
  readonly headers: Headers;
  readonly ok: boolean;
  constructor(
    readonly body: unknown = null,
    init: { status?: number; headers?: HeadersInit } = {},
  ) {
    this.status = init.status ?? 200;
    this.headers = new Headers(init.headers);
    this.ok = this.status < 300;
  }
}

export interface WarmUpTarget {
  /** The app that serves requests: a second instance would warm its own closures only. */
  readonly fetch: (req: Request, env: Env, ctx: ExecutionContext) => Response | Promise<Response>;
  readonly indexVersion: number;
  readonly nDocs: number;
}

const NEW_PAPERS = Array.from({ length: 20 }, (_, i) => DELTA_ID_BASE + 7 * i);

const PACK_PAPERS = 64;

/** Answers the queries of the embed and rank routes with rows of the real shape. */
function madeUpDb(): D1Database {
  const cards = NEW_PAPERS.map((id, i) => ({
    id,
    title: `A made-up paper about graphs, number ${i}`,
    opening: "We study how papers are found. ".repeat(10),
    authors_json: '["Ada Example","Alan Sample","Grace Instance","Edsger Case"]',
    venue_name: "arXiv",
    year: 2026,
    flags: 9,
    doi: i % 2 === 0 ? null : `10.0000/example.${i}`,
    arxiv_id: `2612.${10_000 + i}`,
    openalex_id: null,
  }));
  const ids = NEW_PAPERS.map((id, i) => ({ id, field: 17, subfield: 1702, full: i % 2 }));
  // Answered as already embedded: calling the model needs timers.
  const vec = encodeF16Array(
    Float32Array.from({ length: EMBED_DIM }, (_, i) => ((i % 64) - 32) / 1024),
  ).slice().buffer;
  const recs = encodeBase64(
    Uint8Array.from({ length: PACK_PAPERS * (4 + CODE_BYTES) }, (_, i) =>
      i % (4 + CODE_BYTES) < 4 ? 0 : i * 37,
    ),
  );
  const rows = (sql: string): unknown[] => {
    if (sql.includes("delta_vec_pack")) return [{ chunk: 0, n: PACK_PAPERS, recs }];
    return sql.includes("authors_json") ? cards : ids;
  };
  return {
    prepare: (sql: string) => {
      const query = {
        bind: () => query,
        first: async () => (sql.includes("query_embed_cache") ? { vec } : { v: 400 }),
        all: async () => ({ results: rows(sql), meta: { rows_read: 40 } }),
      };
      return query;
    },
  } as unknown as D1Database;
}

/** A rank request body as the browser sends it: about 300 keyword and 100 vector candidates. */
function requestBody(t: WarmUpTarget, q: string, round: number, withNew: boolean): string {
  // Rare and common words: they take different ways through the new papers (ADR-054).
  const share = round % 2 === 0 ? 0.001 : 0.4;
  let x = round + 1;
  const ids = (n: number): number[] => {
    const out = new Set<number>();
    for (let i = 0; i < n; i++) {
      x = (x * 48_271) % 2_147_483_647;
      out.add(x % t.nDocs);
    }
    return [...out];
  };
  const lex = ids(300);
  const dense = [...new Set([...lex.slice(0, 30), ...ids(70)])];
  return JSON.stringify({
    v: t.indexVersion,
    lex,
    dense,
    lex_scores: lex.map((_, i) => 30.25 - i / 16),
    lex_title_hits: lex.map((_, i) => i % 4),
    dense_scores: dense.map((_, i) => 0.8125 - i / 512),
    ...(withNew
      ? { delta_dense: { ids: NEW_PAPERS, scores: NEW_PAPERS.map((_, i) => 0.75 - i / 256) } }
      : {}),
    df: Object.fromEntries(
      q
        .toLowerCase()
        .split(" ")
        .map((w, i) => [w, Math.round(share * t.nDocs) + i]),
    ),
    pins: [],
    degraded: [],
    partial: false,
    reads: 30,
    bytes: 2_000_000,
  });
}

/** Returns the number of searches run. Throws unless every one was answered in full. */
export async function warmUp(t: WarmUpTarget, rounds = WARM_UP_ROUNDS): Promise<number> {
  const real = globalThis.Response;
  globalThis.Response = StandInResponse as unknown as typeof Response;
  try {
    return await sendSearches(t, rounds);
  } finally {
    globalThis.Response = real;
    clearEmbedMemory();
    resetDeltaDense();
    resetDeltaCount();
  }
}

async function sendSearches(t: WarmUpTarget, rounds: number): Promise<number> {
  const base = {
    RATE_LIMIT: { limit: async () => ({ success: true }) },
    DB: madeUpDb(),
  } as unknown as Env;
  const withNewPapers: Env = { ...base, DELTA_SEARCH_ENABLED: "1" };
  const ctx = { waitUntil() {}, passThroughOnException() {} } as unknown as ExecutionContext;
  const headers = new Headers({
    "content-type": "application/json",
    "cf-connecting-ip": "192.0.2.1", // reserved for documentation: nobody's address
    "x-request-id": "start-up",
  });
  const key = await hmacKey("start-up");
  let answered = 0;
  for (let round = 0; round < rounds; round++) {
    const { q, more = "" } = SEARCHES[round % SEARCHES.length] as (typeof SEARCHES)[number];
    const withNew = Math.floor(round / SEARCHES.length) % 2 === 1;
    const body = requestBody(t, q, round, withNew);
    const req = {
      url: `https://start-up.invalid/v1/search/rank?q=${encodeURIComponent(q)}${more}`,
      method: "POST",
      // As a browser sends it: `readJson` takes its usual path only with a length.
      headers: new Headers([...headers, ["content-length", String(body.length)]]),
      text: async () => body,
    } as unknown as Request;
    const env = withNew ? withNewPapers : base;
    const embed = {
      url: `https://start-up.invalid/v1/search/embed?q=${encodeURIComponent(q)}`,
      method: "GET",
      headers,
    } as unknown as Request;
    const embedded = await t.fetch(embed, env, ctx);
    const ranked = await t.fetch(req, env, ctx);
    if (embedded.status === 200 && ranked.status === 200) answered++;
    const top = (JSON.parse(body) as { lex: number[] }).lex.slice(0, 20);
    await signToken(key, { q, ids: top, s: top.map((_, i) => 1 - i / 32), v: 1, exp: 0, n: "" });
    // Each time as in a new isolate, so that reading vectors and packs gets fast too.
    clearEmbedMemory();
    resetDeltaDense();
  }
  if (answered < rounds) throw new Error(`${answered} of ${rounds} start-up searches answered`);
  return answered;
}
