/**
 * Cost of the server-side search `GET /v1/search` on Cloudflare: replays LitSearch questions
 * and short keyword queries against the deployed Worker, while `wrangler tail` captures
 * Cloudflare's own per-request `cpuTime` (the 10 ms Workers Free limit is on CPU).
 *
 * Since ADR-031 the web app retrieves in the browser, and the Phase 2 gate is measured by
 * `apps/web/scripts/probe-split.ts`. This endpoint serves API clients and the web app's
 * fallback with `SERVER_BUDGET`; its CPU is reported here against the 10 ms Workers Free
 * limit but not gated (ADR-031 §4): it is the path the split search exists to avoid.
 *
 *   tsx src/probe.ts --base https://rpde.<account>.workers.dev [--n 200] [--passes 2]
 *
 * Gates: no failed searches; ≤ 22 index reads per search. Bytes are reported against
 * the soft 1.6 MB budget. Writes docs/results/cloudflare-server-search.{md,json}.
 * Each search costs one query embedding (~0.03–0.05 neurons, ADR-030) unless it is cached.
 */
import { mkdir, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { type Dist, dist } from "./json-stream.js";
import { loadProbeQueries } from "./queries.js";
import { failureOf, startTail, stopTail } from "./tail.js";

export { keywordQuery } from "./queries.js";
export { failureOf } from "./tail.js";

const REPO = resolve(import.meta.dirname, "../../..");
/** Workers Free CPU limit per request; reported, not gated, for this endpoint. */
export const FREE_CPU_LIMIT_MS = 10;
export const READS_GATE = 22;
export const SOFT_BYTES = Math.round(1.6 * 1024 * 1024);

interface Sample {
  readonly pass: number;
  readonly kind: "question" | "keyword";
  readonly status: number;
  readonly clientMs: number;
  readonly reads: number | null;
  readonly bytes: number | null;
  readonly degraded: readonly string[];
  readonly serverTotalMs: number | null;
  readonly requestId: string | null;
  /** Why a non-200 search failed: the problem type, or Cloudflare's error code (e.g. 1102). */
  readonly failure: string | null;
}

async function search(base: string, q: string): Promise<Omit<Sample, "pass" | "kind">> {
  const url = `${base}/v1/search?${new URLSearchParams({ q, mode: "quick", explain: "true" })}`;
  const t0 = performance.now();
  const res = await fetch(url, { headers: { accept: "application/json" } });
  const text = await res.text();
  let body: {
    degraded?: string[];
    stats?: { reads?: number; bytes?: number };
    type?: string;
    title?: string;
  } = {};
  try {
    body = JSON.parse(text) as typeof body;
  } catch {
    // Cloudflare's own error pages are HTML, e.g. "Error 1102" (Worker exceeded CPU).
  }
  const clientMs = performance.now() - t0;
  const total = /total;dur=([\d.]+)/.exec(res.headers.get("server-timing") ?? "");
  return {
    status: res.status,
    clientMs,
    reads: body.stats?.reads ?? null,
    bytes: body.stats?.bytes ?? null,
    degraded: body.degraded ?? [],
    serverTotalMs: total ? Number(total[1]) : null,
    requestId: res.headers.get("x-request-id"),
    failure: res.ok ? null : failureOf(res.status, body, text),
  };
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      base: { type: "string" },
      n: { type: "string", default: "200" },
      passes: { type: "string", default: "2" },
      in: { type: "string", default: join(REPO, "out/sample") },
      "gap-ms": { type: "string", default: "0" },
    },
  });
  if (!values.base) throw new Error("--base is required");
  const base = values.base.replace(/\/$/, "");
  const n = Number(values.n);
  const work = await loadProbeQueries(resolve(values.in), n);

  const tail = startTail(join(REPO, "apps/worker"));
  await sleep(8000); // let the tail session connect before the first request
  const samples: Sample[] = [];
  for (let pass = 1; pass <= Number(values.passes); pass++) {
    for (const w of work) {
      samples.push({ pass, kind: w.kind, ...(await search(base, w.q)) });
      if (Number(values["gap-ms"]) > 0) await sleep(Number(values["gap-ms"]));
    }
    console.log(`pass ${pass}: ${work.length} searches`);
  }
  await sleep(10_000); // tail events arrive a few seconds after the response
  stopTail(tail.proc);

  const cpu = tail.events
    .filter((e) => e.event?.request?.url?.includes("/v1/search") && typeof e.cpuTime === "number")
    .map((e) => e.cpuTime as number);
  const ok = samples.filter((s) => s.status === 200);
  const failures = new Map<string, number>();
  for (const s of samples) {
    if (s.failure !== null) failures.set(s.failure, (failures.get(s.failure) ?? 0) + 1);
  }
  const outcomes = new Map<string, number>();
  for (const e of tail.events) {
    if (!e.event?.request?.url?.includes("/v1/search")) continue;
    const o = e.outcome ?? "unknown";
    outcomes.set(o, (outcomes.get(o) ?? 0) + 1);
  }
  const reads = ok.map((s) => s.reads).filter((x): x is number => x !== null);
  const bytes = ok.map((s) => s.bytes).filter((x): x is number => x !== null);
  const degraded = new Map<string, number>();
  for (const s of ok) for (const d of s.degraded) degraded.set(d, (degraded.get(d) ?? 0) + 1);
  const byPass = (p: number) => dist(ok.filter((s) => s.pass === p).map((s) => s.clientMs));
  const cpuD = dist(cpu);
  const readsD = dist(reads);
  const gates = {
    reads_max: { value: readsD.max, limit: READS_GATE, pass: readsD.max <= READS_GATE },
    errors: { value: samples.length - ok.length, limit: 0, pass: ok.length === samples.length },
  };
  const summary = {
    base,
    when: new Date().toISOString(),
    searches: samples.length,
    tail_events_matched: cpu.length,
    cpu_ms: cpuD,
    reads: readsD,
    bytes: dist(bytes),
    bytes_over_soft_budget: bytes.filter((b) => b > SOFT_BYTES).length,
    server_total_ms: dist(ok.map((s) => s.serverTotalMs).filter((x): x is number => x !== null)),
    client_ms_by_pass: Object.fromEntries(
      Array.from({ length: Number(values.passes) }, (_, i) => [i + 1, byPass(i + 1)]),
    ),
    degraded: Object.fromEntries(degraded),
    failures: Object.fromEntries(failures),
    tail_outcomes: Object.fromEntries(outcomes),
    cpu_over_free_limit: cpu.filter((c) => c > FREE_CPU_LIMIT_MS).length,
    gates,
  };
  await writeReport(summary);
  console.log(JSON.stringify(gates));
  if (!Object.values(gates).every((g) => g.pass)) process.exitCode = 1;
}

const fmt = (d: Dist, unit = "", scale = 1) =>
  `p50 ${(d.p50 / scale).toFixed(1)}${unit}, p90 ${(d.p90 / scale).toFixed(1)}${unit}, ` +
  `p99 ${(d.p99 / scale).toFixed(1)}${unit}, max ${(d.max / scale).toFixed(1)}${unit} (n = ${d.n})`;

const list = (m: Record<string, number>): string =>
  Object.keys(m).length === 0
    ? "none"
    : Object.entries(m)
        .map(([k, v]) => `${k} ${v}`)
        .join(", ");

async function writeReport(s: {
  base: string;
  when: string;
  searches: number;
  tail_events_matched: number;
  cpu_ms: Dist;
  reads: Dist;
  bytes: Dist;
  bytes_over_soft_budget: number;
  server_total_ms: Dist;
  client_ms_by_pass: Record<string, Dist>;
  degraded: Record<string, number>;
  failures: Record<string, number>;
  tail_outcomes: Record<string, number>;
  cpu_over_free_limit: number;
  gates: Record<string, { value: number; limit: number; pass: boolean }>;
}): Promise<void> {
  const dir = join(REPO, "docs/results");
  await mkdir(dir, { recursive: true });
  const mark = (b: boolean) => (b ? "pass" : "**FAIL**");
  const md = [
    "# `GET /v1/search` (server-side search) on Cloudflare",
    "",
    `Generated by \`pnpm --filter @rpde/eval-runner probe\` on ${s.when.slice(0, 10)} against the deployed Worker (Workers Free). ` +
      `${s.searches} searches (LitSearch questions and three-word keyword versions of them, \`mode=quick\`), ` +
      `CPU from Cloudflare's own \`cpuTime\` in \`wrangler tail\` (${s.tail_events_matched} events matched).`,
    "",
    "| Check | Measured | Limit | Result |",
    "|---|---|---|---|",
    `| Worker CPU p99 | ${s.cpu_ms.p99.toFixed(1)} ms | ${FREE_CPU_LIMIT_MS} ms (Workers Free) | reported, not gated (ADR-031 §4); ${s.cpu_over_free_limit} of ${s.cpu_ms.n} requests over |`,
    `| Index reads per search (max) | ${s.gates.reads_max?.value} | ≤ ${READS_GATE} | ${mark(s.gates.reads_max?.pass ?? false)} |`,
    `| Failed searches | ${s.gates.errors?.value} | 0 | ${mark(s.gates.errors?.pass ?? false)} |`,
    "",
    `- **CPU:** ${fmt(s.cpu_ms, " ms")}`,
    `- **Reads:** ${fmt(s.reads)}`,
    `- **Bytes:** ${fmt(s.bytes, " KB", 1024)}; ${s.bytes_over_soft_budget} searches over the soft 1,638 KB budget`,
    `- **Server time (server-timing total):** ${fmt(s.server_total_ms, " ms")}`,
    ...Object.entries(s.client_ms_by_pass).map(
      ([p, d]) => `- **Client wall time, pass ${p}:** ${fmt(d, " ms")}`,
    ),
    `- **Degraded:** ${
      Object.keys(s.degraded).length === 0
        ? "none"
        : Object.entries(s.degraded)
            .map(([k, v]) => `${k} ${v}`)
            .join(", ")
    }`,
    `- **Failures:** ${list(s.failures)}`,
    `- **Cloudflare outcomes (tail):** ${list(s.tail_outcomes)}`,
    "",
  ].join("\n");
  await writeFile(join(dir, "cloudflare-server-search.md"), md);
  await writeFile(join(dir, "cloudflare-server-search.json"), `${JSON.stringify(s, null, 1)}\n`);
}

if (process.argv[1]?.endsWith("probe.ts")) {
  main()
    .then(() => process.exit(process.exitCode ?? 0))
    .catch((e: unknown) => {
      console.error(e);
      process.exit(1);
    });
}
