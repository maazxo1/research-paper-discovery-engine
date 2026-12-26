/**
 * Runs the ranking code on made-up data while the Worker starts (ADR-051). JavaScript is slow
 * the first few times it runs: the first ranking of an isolate cost about 16 ms of CPU, later
 * ones 1–2 ms. Start-up has its own limit (1 s) and does not count against a request's 10 ms.
 *
 * Pure computation only: no I/O, clock or random values are available in global scope. The
 * inputs have the sizes and types of real ones, because V8 compiles for what it has seen.
 */
import { encodeVectorB64 } from "@rpde/codecs";
import { CoreFeatures, FeatureWriter, type LtrForest, type LtrModel } from "@rpde/index-format";
import { plan as makePlan } from "@rpde/query-parser";
import { FEATURES, N_FEATURES, type RetrievedLists } from "@rpde/ranking";
import { facets, fuse, querySignals, rankPool } from "@rpde/search";
import { EMBED_DIM } from "../embedder.js";
import type { RankBody } from "./rank-route.js";

const ROUNDS = 8;
const DOCS = 512;
const TREES = 80;
const DEPTH = 5;

const QUERIES = [
  "graph neural networks for molecules",
  "How do transformers handle long documents?",
  "BERT pre-training year:2018..2020",
  "vaswani attention",
];

/** Complete trees over all features, with both kinds of missing-value handling. */
function forest(): LtrForest {
  const perTree = 2 ** (DEPTH + 1) - 1;
  const inner = 2 ** DEPTH - 1;
  const n = TREES * perTree;
  const f = {
    nFeatures: N_FEATURES,
    roots: Int32Array.from({ length: TREES }, (_, t) => t * perTree),
    feature: new Int16Array(n),
    threshold: new Float64Array(n),
    left: new Int32Array(n),
    right: new Int32Array(n),
    defaultLeft: new Uint8Array(n),
    missing: new Uint8Array(n),
    value: new Float64Array(n),
  };
  for (let i = 0; i < n; i++) {
    const k = i % perTree;
    const root = i - k;
    const split = k < inner;
    f.feature[i] = split ? (i * 7) % N_FEATURES : -1;
    f.threshold[i] = (i % 11) / 3;
    f.left[i] = split ? root + 2 * k + 1 : -1;
    f.right[i] = split ? root + 2 * k + 2 : -1;
    f.defaultLeft[i] = i % 2;
    f.missing[i] = i % 3 === 0 ? 2 : 0;
    f.value[i] = (i % 17) / 100;
  }
  return f;
}

function features(): CoreFeatures {
  const w = new FeatureWriter(DOCS);
  for (let d = 0; d < DOCS; d++) {
    const s = d % 20;
    w.set(d, {
      year: 1990 + (d % 36),
      field: 1 + (s % 5),
      subfield: s,
      flags: d % 32,
      citesLog: d % 200,
      velocity: 0,
      citerankP: 0,
    });
  }
  return new CoreFeatures(w.writeCore(), w.subfieldFields(20));
}

/** A rank request as the browser sends it. */
function requestBody(): string {
  const lex = Array.from({ length: 300 }, (_, i) => (i * 5) % DOCS).filter(
    (d, i, a) => a.indexOf(d) === i,
  );
  const dense = Array.from({ length: 100 }, (_, i) => (i * 3 + 1) % DOCS);
  return JSON.stringify({
    v: 1,
    lex,
    dense,
    lex_scores: lex.map((_, i) => 30.25 - i / 16),
    lex_title_hits: lex.map((_, i) => i % 4),
    dense_scores: dense.map((_, i) => 0.8125 - i / 512),
    df: { graph: 9000, network: 80_000 },
    pins: [],
    degraded: [],
    partial: false,
    reads: 30,
    bytes: 2_000_000,
  });
}

/** The rank route's own request handling, passed in so that exactly that code gets warm. */
export interface RankRequest {
  readonly parse: (json: unknown) => RankBody;
  readonly signalsOf: (body: RankBody) => RetrievedLists | null;
}

/** Returns how many papers were ranked, for the test. */
export function warmUp({ parse, signalsOf }: RankRequest): number {
  const core = features();
  const model: LtrModel = {
    meta: { modelVersion: "warm-up", features: FEATURES, asOfYear: 2026 },
    forest: forest(),
  };
  const text = requestBody();
  const vector = Float32Array.from({ length: EMBED_DIM }, (_, i) => ((i % 64) - 32) / 1024);
  let ranked = 0;
  for (let round = 0; round < ROUNDS; round++) {
    const plan = makePlan(QUERIES[round % QUERIES.length] as string);
    const body = parse(JSON.parse(text));
    const signals = signalsOf(body);
    if (signals === null) continue;
    const pool = fuse(
      [
        { name: "lex", ids: body.lex ?? [], weight: plan.weights.lexical },
        { name: "dense", ids: body.dense ?? [], weight: plan.weights.dense },
      ],
      [],
    );
    const q = querySignals(plan, new Map(Object.entries(body.df)), 1_000_000, 12);
    const r = rankPool(pool, model, q, signals, (i) => ({ src: core, i }), null);
    facets(r.pool, core);
    encodeVectorB64(vector);
    ranked += r.ranked.length;
  }
  return ranked;
}
