/**
 * Runs Deep Search over a question set with several settings and stores each list (ADR-058).
 *
 *   pnpm --filter @rpde/ai-proxy dev                       # Cloudflare's models, on this PC only
 *   pnpm --filter @rpde/web deep:eval --base http://127.0.0.1:8804 \
 *     --questions ../../out/full/deep/dev.jsonl --out ../../out/full/deep --name dev \
 *     --settings "s4c1e0,s2c1e0" [--cap 4500]
 *
 * A setting is s<sub-searches>c<citations 0|1>e<enough good papers, 0 = one round>, or the same
 * with "f" in front for the fused order without grades. `--name` keeps its own stored answers.
 * Stops at the day's neuron cap (UTC); the same command goes on where it stopped.
 */
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import type { AssetSource } from "@rpde/index-access";
import { browserSearchApi } from "../src/lib/browser-search.js";
import { type DeepSettings, runDeepSearch } from "../src/lib/deep-search.js";
import { browserIndexSource, createIndexClient } from "../src/lib/index-client.js";
import type { SearchApi, SearchResponse } from "../src/lib/search-api.js";
import { append, OutOfNeurons, openAi, rows } from "./ai-budget.js";
import { cachedDeepApi } from "./deep-cache.js";

const { values } = parseArgs({
  options: {
    base: { type: "string", default: "http://127.0.0.1:8804" },
    ai: { type: "string", default: "http://127.0.0.1:8812" },
    questions: { type: "string" },
    out: { type: "string" },
    name: { type: "string" },
    settings: { type: "string" },
    cap: { type: "string", default: "4500" },
    parallel: { type: "string", default: "3" },
  },
});
if (!values.questions || !values.out || !values.name || !values.settings) {
  throw new Error("deep:eval needs --questions, --out, --name and --settings");
}
const out = resolve(values.out);
mkdirSync(out, { recursive: true });
const cap = Number(values.cap);

interface Setting extends DeepSettings {
  readonly name: string;
  readonly graded: boolean;
}
const settings: Setting[] = values.settings.split(",").map((name) => {
  const m = /^(f?)s(\d)c([01])e(\d+)$/.exec(name);
  if (m === null) throw new Error(`not a setting: ${name}`);
  return {
    name,
    graded: m[1] === "",
    subSearches: Number(m[2]),
    citations: m[3] === "1",
    enoughGood: Number(m[4]),
  };
});

const ai = openAi({ dir: out, name: values.name, url: values.ai, cap });

// ---- the site, as a browser sees it; files and searches are read once ---------------------------
const base = values.base.replace(/\/$/, "");
const http = browserIndexSource(base);
const files = new Map<string, Promise<Uint8Array | null>>();
const source: AssetSource = {
  get: (path) => {
    let f = files.get(path);
    if (f === undefined) {
      f = http.get(path);
      f.catch(() => files.delete(path));
      files.set(path, f);
      // Bounded: about 1 GB at 100 KB a file.
      if (files.size > 10_000) files.delete(files.keys().next().value as string);
    }
    return f;
  },
};
const getClient = createIndexClient(source);
const live = browserSearchApi({
  getClient,
  fetch: (input, init) => fetch(base + String(input), init),
  fallback: () => Promise.reject(new Error("search in the browser failed")),
});
const searches = new Map<string, Promise<SearchResponse>>();
const search: SearchApi = (query) => {
  let r = searches.get(query);
  if (r === undefined) {
    r = (async () => {
      for (let attempt = 1; ; attempt++) {
        try {
          const x = await live(query);
          if (x.degraded.length === 0) return x;
          throw new Error(`degraded: ${x.degraded.join(", ")}`);
        } catch (e) {
          if (attempt === 5) throw e;
          // The per-minute limit needs a while to pass.
          await new Promise((w) => setTimeout(w, 4000 * attempt));
        }
      }
    })();
    r.catch(() => searches.delete(query));
    searches.set(query, r);
  }
  return r;
};

// ---- the runs -----------------------------------------------------------------------------------
interface Question {
  readonly qid: number;
  readonly query: string;
}
const questions = rows<Question>(resolve(values.questions));
const RUNS = join(out, `${values.name}.runs.jsonl`);
const done = new Set(
  rows<{ qid: number; setting: string }>(RUNS).map((r) => `${r.qid} ${r.setting}`),
);
const queue = questions.filter((q) => settings.some((s) => !done.has(`${q.qid} ${s.name}`)));
let stopped = false;
let failed = 0;

async function one(q: Question, s: Setting): Promise<void> {
  const cached = cachedDeepApi(q.query, ai.store, ai.call);
  let fatal: unknown;
  // `runDeepSearch` turns a failed step into a note; here the first failure is kept.
  const strict =
    <A extends unknown[], T>(f: (...a: A) => Promise<T>) =>
    (...a: A): Promise<T> =>
      f(...a).catch((e: unknown) => {
        fatal ??= e;
        throw e;
      });
  const { api } = cached;
  const t0 = performance.now();
  const r = await runDeepSearch(
    q.query,
    {
      api: {
        plan: strict(api.plan),
        planMore: strict(api.planMore),
        grade: s.graded ? strict(api.grade) : async () => null,
        explain: api.explain,
      },
      search: strict(search) as SearchApi,
      getClient,
    },
    new AbortController().signal,
    () => {},
    s,
  );
  if (fatal !== undefined) throw fatal;
  if (s.graded && r.notes.length > 0) throw new Error(r.notes.join(" "));
  append(RUNS, [
    {
      qid: q.qid,
      setting: s.name,
      docs: r.rows.map((x) => x.hit.doc),
      scores: r.rows.map((x) => x.score),
      queries: r.queries,
      round: r.round,
      found: r.found,
      graded: r.graded,
      dropped: r.dropped,
      neurons: Math.round(cached.cost() * 10) / 10,
      ms: Math.round(performance.now() - t0),
    },
  ]);
}

async function worker(): Promise<void> {
  for (let q = queue.shift(); q !== undefined && !stopped; q = queue.shift()) {
    for (const s of settings) {
      if (done.has(`${q.qid} ${s.name}`)) continue;
      try {
        await one(q, s);
      } catch (e) {
        if (e instanceof OutOfNeurons) {
          stopped = true;
          return;
        }
        failed++;
        console.error(`question ${q.qid} ${s.name}: ${String(e)}`);
      }
    }
    console.log(
      `${questions.length - queue.length} / ${questions.length}, ${ai.spent().toFixed(0)} neurons today`,
    );
  }
}
await Promise.all(Array.from({ length: Number(values.parallel) }, worker));
console.log(
  `${stopped ? `stopped at today's ${cap} neurons` : "finished"}; ${failed} runs failed, ${ai.repeated()} model calls repeated`,
);
if (failed > 0) process.exitCode = 1;
