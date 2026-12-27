/**
 * Cloudflare's own per-request measurements, captured with `wrangler tail --format json`.
 * The 10 ms Workers Free limit is on CPU time, which only Cloudflare can measure (a Worker's
 * clocks do not advance during computation), so the probes read `cpuTime` from the tail.
 *
 * Shared by `src/probe.ts` (server search) and `apps/web/scripts/probe-split.ts` (ADR-031).
 */
import { type ChildProcess, spawn, spawnSync } from "node:child_process";
import { splitJsonObjects } from "./json-stream.js";

export interface TailEvent {
  readonly cpuTime?: number;
  readonly wallTime?: number;
  /** "ok", or e.g. "exceededCpu" / "exception" / "canceled". */
  readonly outcome?: string;
  readonly scriptVersion?: { readonly id?: string };
  readonly event?: {
    readonly request?: {
      readonly url?: string;
      readonly method?: string;
      readonly cf?: { readonly colo?: string };
    };
  };
  readonly logs?: readonly { readonly message?: readonly unknown[] }[];
}

/** Whether this request was the first of a fresh isolate (the Worker logs `isolate_start`). */
export function isFreshIsolate(e: TailEvent): boolean {
  return (e.logs ?? []).some((l) => JSON.stringify(l.message ?? []).includes("isolate_start"));
}

export interface Tail {
  readonly proc: ChildProcess;
  /** Events received so far (they arrive a few seconds after each response). */
  readonly events: TailEvent[];
}

/** Starts `wrangler tail <worker>` in `workerDir` (where its wrangler config is). */
export function startTail(workerDir: string, worker = "rpde"): Tail {
  const events: TailEvent[] = [];
  const proc = spawn(
    "npx",
    ["wrangler", "tail", worker, "--format", "json", "--method", "GET", "--method", "POST"],
    {
      cwd: workerDir,
      shell: process.platform === "win32",
      stdio: ["ignore", "pipe", "pipe"],
    },
  );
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

/** Stops wrangler tail and its children (on Windows `kill` stops only the shell). */
export function stopTail(proc: ChildProcess): void {
  if (proc.pid === undefined || proc.exitCode !== null) return;
  if (process.platform === "win32") {
    // Waits: a probe that exits at once took this command down with it, and left the tail running.
    spawnSync("taskkill", ["/pid", String(proc.pid), "/T", "/F"], { stdio: "ignore" });
  } else {
    proc.kill();
  }
}

/** The request path of a tail event, or null. */
export function tailPath(e: TailEvent): string | null {
  const url = e.event?.request?.url;
  if (url === undefined) return null;
  try {
    return new URL(url).pathname;
  } catch {
    return null;
  }
}

/** A short label for a failed request: the problem type, or Cloudflare's error code (1102). */
export function failureOf(status: number, body: { type?: string; title?: string }, text: string) {
  if (body.type !== undefined) return `${status} ${body.type.split("/").pop() ?? body.type}`;
  const cf = /error(?: code)?:? (1\d{3})/i.exec(text);
  return cf ? `${status} cloudflare-${cf[1]}` : `${status}`;
}
