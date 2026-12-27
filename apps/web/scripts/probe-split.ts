/**
 * ADR-031 gate on Cloudflare: the web app's split search, measured where the 10 ms Workers
 * Free CPU limit applies. Each search runs the web app's real search module
 * (`browserSearchApi`) from Node: retrieval over the deployed static index, then
 * `GET /v1/search/embed` and `POST /v1/search/rank`, exactly the requests a browser makes.
 * `wrangler tail` records Cloudflare's own `cpuTime` and outcome for each of them.
 *
 *   pnpm --filter @rpde/web probe:split --base https://rpde.<account>.workers.dev
 *     [--n 200] [--passes 2] [--in out/sample] [--rerank]
 *
 * Gates (doc 10, Phase 2 exit as amended by ADR-031): embed and rank `cpuTime` p99 ≤ 9 ms
 * each (and rerank, with `--rerank`); zero failed requests, zero non-ok tail outcomes, no fallback to `GET /v1/search`.
 * Writes docs/results/cloudflare-exit-check.{md,json}. Cost: one query embedding per new query
 * (~0.03–0.05 neurons; repeats are served from the Worker's embedding cache).
 *
 * `--compare <live>,<candidate>` judges a candidate version by the rule of ADR-055 instead: both
 * versions must be in the current deployment (the candidate at 0% of traffic), searches
 * alternate between them, and the result is written to docs/results/cpu-compare.json only.
 * `--trial <version>` judges the version that serves all visitors, without a second one, and ends
 * at the first failure; `--steady-ms` then adds searches at a steady high rate. Exit code 1: a limit was
 * broken, roll back. 2: no limit broken, but too few requests reported. Result: cpu-trial.json.
 * Use `--gap-ms`: the tail drops events above about one a second.
 *
 * `--rerank` also sends the refinement request the page sends after its first results, with the
 * same titles and snippets (~0.9 neurons each). The Worker allows 30 a minute per client, so a
 * search that comes sooner than that after the last refinement goes without one. A refinement
 * that times out keeps the page's order by design: it is reported, not counted as a failure.
 */
import { mkdir, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { cpuGate, type VersionRun } from "@rpde/eval-runner/cpu-gate";
import { type Dist, dist } from "@rpde/eval-runner/json-stream";
import { loadProbeQueries, type ProbeQuery } from "@rpde/eval-runner/queries";
import {
  failureOf,
  isFreshIsolate,
  startTail,
  stopTail,
  type TailEvent,
  tailPath,
} from "@rpde/eval-runner/tail";
import { browserSearchApi } from "../src/lib/browser-search.js";
import { browserIndexSource, createIndexClient } from "../src/lib/index-client.js";
import { rerankItems } from "../src/lib/rerank.js";
import { type SearchResponse, toApiQuery } from "../src/lib/search-api.js";
import { toResult } from "../src/lib/search-query.js";

const REPO = resolve(import.meta.dirname, "../../..");
export const CPU_P99_GATE_MS = 9;
const ENDPOINTS = ["/v1/search/embed", "/v1/search/rank", "/v1/search/rerank"] as const;
/** Just over 2 s: under the Worker's 30 refinements a minute (RERANKS_PER_MINUTE). */
const RERANK_EVERY_MS = 2100;
/** Pause between searches of the steady part of a trial. */
const STEADY_GAP_MS = 150;
type Endpoint = (typeof ENDPOINTS)[number];

interface Call {
  readonly path: string;
  readonly status: number;
  readonly failure: string | null;
  /** Wall time of the request as seen from this PC. */
  readonly ms: number;
}

interface Sample {
  /** The Worker version asked for (`--compare`). */
  readonly version: string | null;
  readonly pass: number;
  readonly kind: ProbeQuery["kind"];
  readonly q: string;
  readonly ms: number;
  readonly calls: readonly Call[];
  readonly degraded: readonly string[];
  readonly reads: number | null;
  readonly bytes: number | null;
  readonly fallback: boolean;
  readonly error: string | null;
  readonly rerank: Rerank | null;
}

interface Rerank {
  readonly neurons: number | null;
  /** Why the page's order was kept ("rerank": timeout or model error), if it was. */
  readonly degraded: readonly string[];
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      base: { type: "string" },
      n: { type: "string", default: "200" },
      passes: { type: "string", default: "2" },
      in: { type: "string", default: join(REPO, "out/sample") },
      /** Pause between searches: wrangler tail samples events when requests come back to back. */
      "gap-ms": { type: "string", default: "0" },
      rerank: { type: "boolean", default: false },
      /** Seconds between two refinements (visitors have 1,000 a day). */
      "rerank-every-ms": { type: "string", default: String(RERANK_EVERY_MS) },
      compare: { type: "string" },
      trial: { type: "string" },
      "steady-ms": { type: "string", default: "0" },
      worker: { type: "string", default: "rpde" },
      /** "Show ranking details", which the page has off by default. */
      details: { type: "boolean", default: false },
    },
  });
  if (!values.base) throw new Error("--base is required");
  const base = values.base.replace(/\/$/, "");
  const passes = Number(values.passes);
  const gap = Number(values["gap-ms"]);
  const work = await loadProbeQueries(resolve(values.in), Number(values.n));
  const trial = values.trial;
  const versions = values.compare?.split(",") ?? (trial === undefined ? [] : [trial]);
  if (values.compare !== undefined && versions.length !== 2) {
    throw new Error("--compare needs two version ids: <live>,<candidate>");
  }
  let version: string | null = null;

  // One index client for the whole run, as in one browser tab (manifest and centroids are
  // read once). Node has no HTTP cache, so every search downloads its packs and clusters.
  const getClient = createIndexClient(browserIndexSource(base));
  let calls: Call[] = [];
  let fallback = false;
  const recorded = async (input: unknown, init?: RequestInit): Promise<Response> => {
    const path = String(input);
    const t0 = performance.now();
    const headers = new Headers(init?.headers);
    if (version !== null && trial === undefined) {
      headers.set("cloudflare-workers-version-overrides", `${values.worker}="${version}"`);
    }
    const res = await fetch(base + path, { ...init, headers });
    let failure: string | null = null;
    if (!res.ok) {
      const text = await res.clone().text();
      let body: { type?: string } = {};
      try {
        body = JSON.parse(text) as typeof body;
      } catch {
        // Cloudflare's own error pages are text, e.g. "error code: 1102".
      }
      failure = failureOf(res.status, body, text);
    }
    calls.push({
      path: new URL(path, base).pathname,
      status: res.status,
      failure,
      ms: performance.now() - t0,
    });
    return res;
  };
  /** The page's refinement request (lib/rerank.ts), keeping what the page ignores. */
  const rerank = async (r: SearchResponse): Promise<Rerank | null> => {
    if (r.rerank_token === undefined) return null;
    const page = await toResult(r, await getClient());
    const items = rerankItems(r.rerank_docs ?? [], page.hits);
    if (items === null) throw new Error("rerank: a card of the first page is missing");
    const res = await recorded("/v1/search/rerank", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ rerank_token: r.rerank_token, items }),
    });
    if (!res.ok) return null; // already recorded as a failed call
    const body = (await res.json()) as { neurons?: number; degraded?: string[] };
    return { neurons: body.neurons ?? null, degraded: body.degraded ?? [] };
  };
  const api = browserSearchApi({
    getClient,
    fetch: recorded,
    fallback: async () => {
      fallback = true;
      throw new Error("the browser search fell back to GET /v1/search");
    },
  });

  const tail = startTail(join(REPO, "apps/worker"));
  await sleep(8000); // let the tail session connect before the first request
  const samples: Sample[] = [];
  let lastRerank = Number.NEGATIVE_INFINITY;
  const steadyMs = Number(values["steady-ms"]);
  let steadyEnd = Number.POSITIVE_INFINITY;
  let failed = false;
  for (let pass = 1; !failed && (pass <= passes || performance.now() < steadyEnd); pass++) {
    const steady = pass > passes;
    if (steady && steadyMs <= 0) break;
    if (steady && steadyEnd === Number.POSITIVE_INFINITY) steadyEnd = performance.now() + steadyMs;
    for (const [i, w] of work.entries()) {
      if (failed || (steady && performance.now() >= steadyEnd)) break;
      // Every query goes to both versions over two passes, and neighbours in time to different ones.
      version = versions[(i + pass) % versions.length] ?? null;
      calls = [];
      fallback = false;
      const query = toApiQuery({ q: w.q, ...(values.details ? { explain: true } : {}) });
      const t0 = performance.now();
      let r: SearchResponse | null = null;
      let error: string | null = null;
      try {
        r = await api(query, undefined, undefined);
      } catch (e) {
        error = e instanceof Error ? e.message : String(e);
      }
      const ms = performance.now() - t0; // the first results: refinement comes after them
      let refined: Rerank | null = null;
      if (
        values.rerank &&
        r !== null &&
        performance.now() - lastRerank >= Number(values["rerank-every-ms"])
      ) {
        lastRerank = performance.now();
        try {
          refined = await rerank(r);
        } catch (e) {
          error = e instanceof Error ? e.message : String(e);
        }
      }
      const stats = (r as { stats?: { reads?: number; bytes?: number } } | null)?.stats;
      samples.push({
        version,
        pass,
        kind: w.kind,
        q: w.q,
        ms,
        calls,
        degraded: r?.degraded ?? [],
        reads: stats?.reads ?? null,
        bytes: stats?.bytes ?? null,
        fallback,
        error,
        rerank: refined,
      });
      failed = trial !== undefined && (error !== null || calls.some((c) => c.failure !== null));
      if (failed) console.log(`stopped at a failure: ${w.q}: ${error} ${JSON.stringify(calls)}`);
      // Steady: about 100 searches a minute, under the limit of 300 requests a minute per visitor.
      if (gap > 0) await sleep(steady ? STEADY_GAP_MS : gap);
    }
    console.log(`pass ${pass}${steady ? " (steady)" : ""}: ${samples.length} searches so far`);
  }
  await sleep(10_000); // tail events arrive a few seconds after the response
  stopTail(tail.proc);

  if (values.compare !== undefined) {
    const [live, candidate] = versions as [string, string];
    await compare(live, candidate, samples, tail.events);
    return;
  }
  if (trial !== undefined) {
    const run = versionRun(trial, samples, tail.events);
    const gate = cpuGate(run, null);
    const out = { when: new Date().toISOString(), candidate: run, gate };
    await writeFile(join(REPO, "docs/results/cpu-trial.json"), `${JSON.stringify(out, null, 1)}\n`);
    printRuns([["trial", run]], gate);
    process.exitCode = gate.pass ? 0 : gate.broken ? 1 : 2;
    return;
  }
  const summary = summarize(base, samples, tail.events, passes, gap, values.rerank, values.details);
  await writeReport(summary);
  console.log(JSON.stringify(summary.gates));
  if (!Object.values(summary.gates).every((g) => g.pass)) process.exitCode = 1;
}

/** One version's share of a `--compare` run. Its CPU comes from the events that name it. */
function versionRun(id: string, samples: readonly Sample[], events: readonly TailEvent[]) {
  const own = samples.filter((s) => s.version === id);
  const calls = own.flatMap((s) => s.calls);
  const evs = events.filter((e) => e.scriptVersion?.id === id);
  const at = (p: Endpoint) => evs.filter((e) => tailPath(e) === p);
  const asked = ENDPOINTS.filter((p) => calls.some((c) => c.path === p));
  const cpuOf = (xs: readonly TailEvent[]) =>
    dist(xs.map((e) => e.cpuTime).filter((x): x is number => typeof x === "number"));
  const failures = calls.filter((c) => c.failure !== null);
  const bad = asked.flatMap(at).filter((e) => (e.outcome ?? "ok") !== "ok");
  const run: VersionRun = {
    cpu: Object.fromEntries(asked.map((p) => [p, cpuOf(at(p))])),
    stopped: Math.max(failures.length, bad.length),
    failedSearches: own.filter((s) => s.error !== null || s.fallback).length,
  };
  return {
    id,
    searches: own.length,
    ...run,
    requests: Object.fromEntries(asked.map((p) => [p, calls.filter((c) => c.path === p).length])),
    data_centres: count(asked.flatMap(at), (e) => e.event?.request?.cf?.colo ?? "unknown"),
    fresh_isolates: cpuOf(asked.flatMap(at).filter(isFreshIsolate)),
    failures: count(failures, (c) => `${c.path} ${c.failure}`),
    errors: count(own, (s) => s.error),
    degraded: count(
      own.flatMap((s) => s.degraded),
      (d) => d,
    ),
  };
}

async function compare(
  liveId: string,
  candidateId: string,
  samples: readonly Sample[],
  events: readonly TailEvent[],
): Promise<void> {
  const live = versionRun(liveId, samples, events);
  const candidate = versionRun(candidateId, samples, events);
  const gate = cpuGate(candidate, live);
  const out = { when: new Date().toISOString(), live, candidate, gate };
  await writeFile(join(REPO, "docs/results/cpu-compare.json"), `${JSON.stringify(out, null, 1)}\n`);
  printRuns(
    [
      ["live", live],
      ["candidate", candidate],
    ],
    gate,
  );
  if (!gate.pass) process.exitCode = 1;
}

function printRuns(
  runs: readonly (readonly [string, ReturnType<typeof versionRun>])[],
  gate: ReturnType<typeof cpuGate>,
): void {
  for (const [name, v] of runs) {
    console.log(`${name.padEnd(9)} ${v.id}  ${v.searches} searches`);
    for (const [p, d] of Object.entries(v.cpu)) {
      console.log(`  ${p}: ${fmt(d, " ms")} of ${v.requests[p]} requests`);
    }
    console.log(
      `  ${list(v.data_centres)}; failures ${list(v.failures)}; errors ${list(v.errors)}`,
    );
  }
  for (const c of gate.checks) {
    console.log(`${c.pass ? "pass" : "FAIL"}  ${c.name}: ${c.value} (${c.limit})`);
  }
}

type Summary = ReturnType<typeof summarize>;

function count<T>(xs: Iterable<T>, key: (x: T) => string | null): Record<string, number> {
  const m: Record<string, number> = {};
  for (const x of xs) {
    const k = key(x);
    if (k !== null) m[k] = (m[k] ?? 0) + 1;
  }
  return m;
}

function summarize(
  base: string,
  samples: readonly Sample[],
  events: readonly TailEvent[],
  passes: number,
  gap: number,
  withRerank: boolean,
  details: boolean,
) {
  const perEndpoint = Object.fromEntries(
    ENDPOINTS.map((p) => {
      const evs = events.filter((e) => tailPath(e) === p);
      const cpu = evs.map((e) => e.cpuTime).filter((x): x is number => typeof x === "number");
      const requests = samples.flatMap((s) => s.calls).filter((c) => c.path === p).length;
      return [
        p,
        {
          requests,
          tail_events: evs.length,
          cpu_ms: dist(cpu),
          cpu_ms_fresh_isolate: dist(
            evs
              .filter(isFreshIsolate)
              .map((e) => e.cpuTime)
              .filter((x): x is number => typeof x === "number"),
          ),
          cpu_ms_warm_isolate: dist(
            evs
              .filter((e) => !isFreshIsolate(e))
              .map((e) => e.cpuTime)
              .filter((x): x is number => typeof x === "number"),
          ),
          outcomes: count(evs, (e) => e.outcome ?? "unknown"),
        },
      ];
    }),
  ) as Record<
    Endpoint,
    {
      requests: number;
      tail_events: number;
      cpu_ms: Dist;
      cpu_ms_fresh_isolate: Dist;
      cpu_ms_warm_isolate: Dist;
      outcomes: Record<string, number>;
    }
  >;

  const allCalls = samples.flatMap((s) => s.calls);
  const failedCalls = allCalls.filter((c) => c.failure !== null);
  const failedSearches = samples.filter((s) => s.error !== null || s.fallback);
  const notOk = ENDPOINTS.reduce(
    (n, p) =>
      n +
      Object.entries(perEndpoint[p].outcomes)
        .filter(([o]) => o !== "ok")
        .reduce((a, [, v]) => a + v, 0),
    0,
  );
  const ok = samples.filter((s) => s.error === null);
  const embedCpu = perEndpoint["/v1/search/embed"].cpu_ms;
  const rankCpu = perEndpoint["/v1/search/rank"].cpu_ms;
  const rerankCpu = perEndpoint["/v1/search/rerank"].cpu_ms;
  const reranks = samples.map((s) => s.rerank).filter((x): x is Rerank => x !== null);
  const gates = {
    embed_cpu_p99: {
      value: embedCpu.p99,
      limit: CPU_P99_GATE_MS,
      pass: embedCpu.n > 0 && embedCpu.p99 <= CPU_P99_GATE_MS,
    },
    rank_cpu_p99: {
      value: rankCpu.p99,
      limit: CPU_P99_GATE_MS,
      pass: rankCpu.n > 0 && rankCpu.p99 <= CPU_P99_GATE_MS,
    },
    ...(withRerank
      ? {
          rerank_cpu_p99: {
            value: rerankCpu.p99,
            limit: CPU_P99_GATE_MS,
            pass: rerankCpu.n > 0 && rerankCpu.p99 <= CPU_P99_GATE_MS,
          },
        }
      : {}),
    failed_requests: { value: failedCalls.length, limit: 0, pass: failedCalls.length === 0 },
    failed_searches: {
      value: failedSearches.length,
      limit: 0,
      pass: failedSearches.length === 0,
    },
    non_ok_tail_outcomes: { value: notOk, limit: 0, pass: notOk === 0 },
  };
  return {
    base,
    when: new Date().toISOString(),
    searches: samples.length,
    endpoints: perEndpoint,
    failures: count(failedCalls, (c) => `${c.path} ${c.failure}`),
    errors: count(failedSearches, (s) => s.error ?? "fallback"),
    degraded: count(
      ok.flatMap((s) => s.degraded),
      (d) => d,
    ),
    rerank: withRerank
      ? {
          calls: reranks.length,
          kept_order: count(
            reranks.flatMap((x) => x.degraded),
            (d) => d,
          ),
          neurons: dist(reranks.map((x) => x.neurons).filter((x): x is number => x !== null)),
          client_ms: dist(allCalls.filter((c) => c.path === "/v1/search/rerank").map((c) => c.ms)),
        }
      : null,
    browser_reads: dist(ok.map((s) => s.reads).filter((x): x is number => x !== null)),
    browser_bytes: dist(ok.map((s) => s.bytes).filter((x): x is number => x !== null)),
    search_ms_by_pass: Object.fromEntries(
      Array.from({ length: passes }, (_, i) => [
        i + 1,
        dist(ok.filter((s) => s.pass === i + 1).map((s) => s.ms)),
      ]),
    ),
    /** The slowest searches, with where their time went. */
    slowest: [...samples]
      .sort((a, b) => b.ms - a.ms)
      .slice(0, 5)
      .map((x) => ({
        pass: x.pass,
        q: x.q,
        ms: Math.round(x.ms),
        calls: x.calls.map((c) => `${c.path.split("/").pop()} ${c.status} ${Math.round(c.ms)} ms`),
      })),
    gap_ms: gap,
    details,
    gates,
  };
}

const fmt = (d: Dist, unit = "", scale = 1) =>
  d.n === 0
    ? "no data"
    : `p50 ${(d.p50 / scale).toFixed(1)}${unit}, p90 ${(d.p90 / scale).toFixed(1)}${unit}, ` +
      `p99 ${(d.p99 / scale).toFixed(1)}${unit}, max ${(d.max / scale).toFixed(1)}${unit} (n = ${d.n})`;

const list = (m: Record<string, number>): string =>
  Object.keys(m).length === 0
    ? "none"
    : Object.entries(m)
        .map(([k, v]) => `${k} ${v}`)
        .join(", ");

async function writeReport(s: Summary): Promise<void> {
  const dir = join(REPO, "docs/results");
  await mkdir(dir, { recursive: true });
  const mark = (b: boolean) => (b ? "pass" : "**FAIL**");
  const g = s.gates;
  const md = [
    "# Exit check on Cloudflare (split search, ADR-031)",
    "",
    `Generated by \`pnpm --filter @rpde/web probe:split\` on ${s.when.slice(0, 10)} against the deployed Worker (Workers Free). ` +
      `${s.searches} searches, ${s.gap_ms} ms apart (LitSearch questions and three-word keyword versions of them), each run by the web app's own ` +
      "search module: retrieval over the static index, then `GET /v1/search/embed` and `POST /v1/search/rank`. " +
      `"Show ranking details" was ${s.details ? "on" : "off, as it is by default"}. ` +
      "CPU and outcomes are Cloudflare's own, from `wrangler tail`.",
    "",
    "| Gate | Measured | Limit | Result |",
    "|---|---|---|---|",
    `| \`/v1/search/embed\` CPU p99 | ${g.embed_cpu_p99.value.toFixed(1)} ms | ≤ ${CPU_P99_GATE_MS} ms | ${mark(g.embed_cpu_p99.pass)} |`,
    `| \`/v1/search/rank\` CPU p99 | ${g.rank_cpu_p99.value.toFixed(1)} ms | ≤ ${CPU_P99_GATE_MS} ms | ${mark(g.rank_cpu_p99.pass)} |`,
    ...(g.rerank_cpu_p99 === undefined
      ? []
      : [
          `| \`/v1/search/rerank\` CPU p99 | ${g.rerank_cpu_p99.value.toFixed(1)} ms | ≤ ${CPU_P99_GATE_MS} ms | ${mark(g.rerank_cpu_p99.pass)} |`,
        ]),
    `| Failed Worker requests | ${g.failed_requests.value} | 0 | ${mark(g.failed_requests.pass)} |`,
    `| Failed searches or fallbacks | ${g.failed_searches.value} | 0 | ${mark(g.failed_searches.pass)} |`,
    `| Non-ok tail outcomes (e.g. exceededCpu) | ${g.non_ok_tail_outcomes.value} | 0 | ${mark(g.non_ok_tail_outcomes.pass)} |`,
    "",
    ...ENDPOINTS.filter((p) => s.endpoints[p].requests > 0).flatMap((p) => {
      const e = s.endpoints[p as Endpoint];
      return [
        `- **\`${p}\`:** CPU ${fmt(e.cpu_ms, " ms")}; ${e.requests} requests, ${e.tail_events} tail events; outcomes: ${list(e.outcomes)}`,
        `  - fresh isolates: ${fmt(e.cpu_ms_fresh_isolate, " ms")}; warm isolates: ${fmt(e.cpu_ms_warm_isolate, " ms")}`,
      ];
    }),
    ...(s.rerank === null
      ? []
      : [
          `- **Refinement (rerank):** ${s.rerank.calls} calls; neurons per call ${s.rerank.neurons.n === 0 ? "no data" : `p50 ${s.rerank.neurons.p50.toFixed(2)}, max ${s.rerank.neurons.max.toFixed(2)}`}; ` +
            `time from this PC ${fmt(s.rerank.client_ms, " ms")}; page order kept: ${list(s.rerank.kept_order)}`,
        ]),
    `- **Browser-side reads per search:** ${fmt(s.browser_reads)}`,
    `- **Browser-side bytes per search:** ${fmt(s.browser_bytes, " KB", 1024)} (Node has no HTTP cache; a browser re-reads nothing it already holds)`,
    ...Object.entries(s.search_ms_by_pass).map(
      ([p, d]) => `- **Search time from this PC, pass ${p}:** ${fmt(d, " ms")}`,
    ),
    `- **Degraded flags:** ${list(s.degraded)}`,
    `- **Failures:** ${list(s.failures)}; **errors:** ${list(s.errors)}`,
    `- **Slowest searches:** ${s.slowest.map((x) => `${x.ms} ms (pass ${x.pass}; ${x.calls.join(", ")})`).join("; ")}`,
    "",
    "The previous run of this check measured the whole search inside the Worker and failed (CPU p99 66 ms, 156 of 400 searches stopped with error 1102). " +
      "Spike 08 ([spike-08-search-cpu-on-cloudflare.md](../spikes/spike-08-search-cpu-on-cloudflare.md)) found why, and ADR-031 moved retrieval to the browser. " +
      "The server-side `GET /v1/search`, kept for API clients and as the fallback, is measured separately in [cloudflare-server-search.md](cloudflare-server-search.md).",
    "",
  ].join("\n");
  await writeFile(join(dir, "cloudflare-exit-check.md"), md);
  await writeFile(join(dir, "cloudflare-exit-check.json"), `${JSON.stringify(s, null, 1)}\n`);
}

main()
  .then(() => process.exit(process.exitCode ?? 0))
  .catch((e: unknown) => {
    console.error(e);
    process.exit(1);
  });
