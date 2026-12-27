/**
 * Sends made-up searches through the Worker's own rank route while it starts (ADR-051,
 * ADR-053). JavaScript is slow the first few times it runs: the first ranking of an isolate
 * cost several times the CPU of later ones. Start-up has its own limit (1 s) and does not
 * count against a request's 10 ms.
 *
 * The whole route runs, on the packed index and model, so what gets fast is exactly what
 * searches use. Global scope allows no I/O, timers, clock or random values, and that shapes
 * the inputs: the request is a plain object, because reading a real body counts as I/O; the
 * environment has no reranking key, because a token needs a random nonce (signing is run on
 * its own); and nothing made up stays in a cache that searches read.
 *
 * Half of the searches also include new papers, answered by a stand-in for D1.
 */
import { decodeBase64, encodeBase64, encodeVectorB64 } from "@rpde/codecs";
import { CODE_BYTES } from "@rpde/index-format";
import { CodeScorer, DELTA_ID_BASE } from "@rpde/search";
import { EMBED_DIM } from "../embedder.js";
import { resetDeltaCount } from "./delta.js";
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

export interface WarmUpTarget {
  /** The app that serves requests: a second instance would warm its own closures only. */
  readonly fetch: (req: Request, env: Env, ctx: ExecutionContext) => Response | Promise<Response>;
  readonly indexVersion: number;
  readonly nDocs: number;
}

const NEW_PAPERS = Array.from({ length: 20 }, (_, i) => DELTA_ID_BASE + 7 * i);

/** Answers the queries of `delta.ts` with rows of the real shape. */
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
  return {
    prepare: (sql: string) => {
      const query = {
        bind: () => query,
        first: async () => ({ v: 400 }),
        all: async () => ({
          results: sql.includes("authors_json") ? cards : ids,
          meta: { rows_read: 40 },
        }),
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

/** Returns how many searches were answered in full, for the test and the start-up log. */
export async function warmUp(t: WarmUpTarget, rounds = WARM_UP_ROUNDS): Promise<number> {
  const base = { RATE_LIMIT: { limit: async () => ({ success: true }) } } as unknown as Env;
  const withNewPapers: Env = { ...base, DB: madeUpDb(), DELTA_SEARCH_ENABLED: "1" };
  const ctx = { waitUntil() {}, passThroughOnException() {} } as unknown as ExecutionContext;
  const headers = new Headers({
    "content-type": "application/json",
    "cf-connecting-ip": "192.0.2.1", // reserved for documentation: nobody's address
    "x-request-id": "start-up",
  });
  const key = await hmacKey("start-up");
  const vector = Float32Array.from({ length: EMBED_DIM }, (_, i) => ((i % 64) - 32) / 1024);
  const codes = encodeBase64(Uint8Array.from({ length: 64 * CODE_BYTES }, (_, i) => i * 37));
  let answered = 0;
  for (let round = 0; round < rounds; round++) {
    const { q, more = "" } = SEARCHES[round % SEARCHES.length] as (typeof SEARCHES)[number];
    const withNew = Math.floor(round / SEARCHES.length) % 2 === 1;
    const body = requestBody(t, q, round, withNew);
    const req = {
      url: `https://start-up.invalid/v1/search/rank?q=${encodeURIComponent(q)}${more}`,
      method: "POST",
      headers,
      text: async () => body,
    } as unknown as Request;
    if ((await t.fetch(req, withNew ? withNewPapers : base, ctx)).status === 200) answered++;
    const top = (JSON.parse(body) as { lex: number[] }).lex.slice(0, 20);
    await signToken(key, { q, ids: top, s: top.map((_, i) => 1 - i / 32), v: 1, exp: 0, n: "" });
    // The embed route's own computation.
    encodeVectorB64(vector);
    const scorer = new CodeScorer(vector);
    const recs = decodeBase64(codes);
    for (let at = 0; at < recs.length; at += CODE_BYTES) scorer.score(recs, at);
  }
  resetDeltaCount();
  return answered;
}
