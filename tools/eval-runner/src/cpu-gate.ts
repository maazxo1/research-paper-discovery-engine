/**
 * The CPU pass rule for a deploy (ADR-055, doc 09 §6). Workers Free gives a request 10 ms of CPU,
 * lets unused time roll over, and stops a Worker that is over constantly. So the rule looks at
 * typical and high CPU, at requests really stopped, and at the version live now, measured in
 * the same minutes: Cloudflare's shared servers can be twice as slow from one hour to the next.
 */
import type { Dist } from "./json-stream.js";

export const MAX_MEDIAN_MS = 5;
export const MAX_P90_MS = 9;
/** Reported requests an endpoint needs before its numbers count. */
export const MIN_REPORTED = 300;
/** Cloudflare reports whole milliseconds, so a difference of 1 ms may be rounding. */
export const MAX_SLOWER_MS = 1;

export interface VersionRun {
  /** CPU per endpoint, from `wrangler tail`. */
  readonly cpu: Readonly<Record<string, Dist>>;
  /** Requests Cloudflare stopped or that failed, as the client or the tail saw them. */
  readonly stopped: number;
  /** Searches without a full answer. */
  readonly failedSearches: number;
}

export interface Check {
  readonly name: string;
  readonly value: number;
  readonly limit: string;
  readonly pass: boolean;
}

/** Judges `candidate`; `live` is the version serving visitors, measured in the same run. */
export function cpuGate(
  candidate: VersionRun,
  live: VersionRun,
): { checks: Check[]; pass: boolean } {
  const checks: Check[] = [
    {
      name: "requests stopped or failed",
      value: candidate.stopped,
      limit: "0",
      pass: candidate.stopped === 0,
    },
    {
      name: "failed searches",
      value: candidate.failedSearches,
      limit: "0",
      pass: candidate.failedSearches === 0,
    },
  ];
  for (const [endpoint, c] of Object.entries(candidate.cpu)) {
    const l = live.cpu[endpoint];
    const reported = Math.min(c.n, l?.n ?? 0);
    checks.push({
      name: `${endpoint}: reported requests, fewer of both versions`,
      value: reported,
      limit: `≥ ${MIN_REPORTED}`,
      pass: reported >= MIN_REPORTED,
    });
    for (const [q, own] of [
      ["p50", MAX_MEDIAN_MS],
      ["p90", MAX_P90_MS],
    ] as const) {
      const max = Math.min(own, (l?.[q] ?? Number.NaN) + MAX_SLOWER_MS);
      checks.push({
        name: `${endpoint}: CPU ${q}`,
        value: c[q],
        limit: `≤ ${own} ms, and ≤ live + ${MAX_SLOWER_MS} (${l?.[q] ?? "no data"} + ${MAX_SLOWER_MS})`,
        pass: c[q] <= max, // false when either is NaN
      });
    }
  }
  return { checks, pass: checks.every((x) => x.pass) };
}
