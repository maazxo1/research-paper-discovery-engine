/**
 * Phase 2 exit check on Cloudflare (step 2.8): replays LitSearch questions and short keyword
 * queries against the deployed `/v1/search`, while `wrangler tail` captures Cloudflare's own
 * per-request `cpuTime` (the 10 ms Workers Free limit is on CPU, not wall time).
 *
 *   tsx src/probe.ts --base https://rpde.<account>.workers.dev [--n 200] [--passes 2]
 *
 * Gates (doc 10, Phase 2 exit): CPU p99 ≤ 9 ms; ≤ 22 index reads per search. Bytes are
 * reported against the soft 1.6 MB budget. Writes docs/results/cloudflare-exit-check.{md,json}.
 * Each search costs one query embedding (~0.03–0.05 neurons, ADR-030) unless it is cached.
 */
import { type ChildProcess, spawn } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { type Dist, dist, splitJsonObjects } from "./json-stream.js";
import type { PreparedQuery } from "./main.js";

const REPO = resolve(import.meta.dirname, "../../..");
export const CPU_P99_GATE_MS = 9;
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

interface TailEvent {
  readonly cpuTime?: number;
  readonly wallTime?: number;
  readonly outcome?: string;
  readonly event?: { readonly request?: { readonly url?: string } };
}

/** Keyword-style queries: the three longest distinct words of a question. */
export function keywordQuery(text: string): string {
  const words = [...new Set(text.toLowerCase().match(/[a-z][a-z-]{3,}/g) ?? [])];
  return words
    .sort((a, b) => b.length - a.length || (a < b ? -1 : 1))
    .slice(0, 3)
    .join(" ");
}

function startTail(workerDir: string): { proc: ChildProcess; events: TailEvent[] } {
  const events: TailEvent[] = [];
  const proc = spawn("npx", ["wrangler", "tail", "rpde", "--format", "json"], {
    cwd: workerDir,
    shell: process.platform === "win32",
    stdio: ["ignore", "pipe", "pipe"],
  });
  let buf = "";
  proc.stdout?.setEncoding("utf8");
  proc.stdout?.on("data", (chunk: string) => {
    const { objects, rest } = splitJsonObjects(buf + chunk);
    buf = rest;
    for (const o of objects) events.push(o as TailEvent);
  });
  proc.stderr?.setEncoding("utf8");
  proc.stderr?.on("data", (s: string) => {
    if (/error/i.test(s)) console.error(`[tail] ${s.trim()}`);
  });
  return { proc, events };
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

/** A short label for a failed search. */
export function failureOf(status: number, body: { type?: string; title?: string }, text: string) {
  if (body.type !== undefined) return `${status} ${body.type.split("/").pop() ?? body.type}`;
  const cf = /error(?: code)?:? (1\d{3})/i.exec(text);
  return cf ? `${status} cloudflare-${cf[1]}` : `${status}`;
}

/** Stops wrangler tail and its children (on Windows `kill` stops only the shell). */
function stopTail(proc: ChildProcess): void {
  if (proc.pid === undefined || proc.exitCode !== null) return;
  if (process.platform === "win32") {
    spawn("taskkill", ["/pid", String(proc.pid), "/T", "/F"], { stdio: "ignore" });
  } else {
    proc.kill();
  }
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
  const queries = (await readFile(join(resolve(values.in), "eval/queries.jsonl"), "utf8"))
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l) => JSON.parse(l) as PreparedQuery)
    .slice(0, Math.ceil(n / 2));
  const work = queries.flatMap((q) => [
    { kind: "question" as const, q: q.query },
    { kind: "keyword" as const, q: keywordQuery(q.query) },
  ]);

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
    cpu_p99: {
      value: cpuD.p99,
      limit: CPU_P99_GATE_MS,
      pass: cpuD.n > 0 && cpuD.p99 <= CPU_P99_GATE_MS,
    },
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
  gates: Record<string, { value: number; limit: number; pass: boolean }>;
}): Promise<void> {
  const dir = join(REPO, "docs/results");
  await mkdir(dir, { recursive: true });
  const mark = (b: boolean) => (b ? "pass" : "**FAIL**");
  const md = [
    "# Phase 2 exit check on Cloudflare",
    "",
    `Generated by \`pnpm --filter @rpde/eval-runner probe\` on ${s.when.slice(0, 10)} against the deployed Worker (Workers Free). ` +
      `${s.searches} searches (LitSearch questions and three-word keyword versions of them, \`mode=quick\`), ` +
      `CPU from Cloudflare's own \`cpuTime\` in \`wrangler tail\` (${s.tail_events_matched} events matched).`,
    "",
    "| Gate | Measured | Limit | Result |",
    "|---|---|---|---|",
    `| Worker CPU p99 | ${s.gates.cpu_p99?.value.toFixed(1)} ms | ≤ ${CPU_P99_GATE_MS} ms | ${mark(s.gates.cpu_p99?.pass ?? false)} |`,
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
  await writeFile(join(dir, "cloudflare-exit-check.md"), md);
  await writeFile(join(dir, "cloudflare-exit-check.json"), `${JSON.stringify(s, null, 1)}\n`);
}

if (process.argv[1]?.endsWith("probe.ts")) {
  main()
    .then(() => process.exit(process.exitCode ?? 0))
    .catch((e: unknown) => {
      console.error(e);
      process.exit(1);
    });
}
