/**
 * The CPU pass rule for a deploy (ADR-055, doc 09 §6). Workers Free gives a request 10 ms of CPU,
 * lets unused time roll over, and stops a Worker that is over constantly. So the rule looks at
 * typical and high CPU, at requests really stopped, and, when given, at a second version measured
 * under the same conditions. The live version is not such a second version: a version without
 * visitors measures about twice as slow, whatever its code (ADR-055).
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
  /** Fails for want of data, not because a limit was broken. */
  readonly short?: boolean;
}

/** Judges `candidate`, against `live` too unless that is null (a trial at 100% of traffic). */
export function cpuGate(
  candidate: VersionRun,
  live: VersionRun | null,
): { checks: Check[]; pass: boolean; broken: boolean } {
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
    const l = live?.cpu[endpoint];
    const reported = live === null ? c.n : Math.min(c.n, l?.n ?? 0);
    checks.push({
      name: `${endpoint}: reported requests${live === null ? "" : ", fewer of both versions"}`,
      value: reported,
      limit: `≥ ${MIN_REPORTED}`,
      pass: reported >= MIN_REPORTED,
      short: reported < MIN_REPORTED,
    });
    for (const [q, own] of [
      ["p50", MAX_MEDIAN_MS],
      ["p90", MAX_P90_MS],
    ] as const) {
      const max = live === null ? own : Math.min(own, (l?.[q] ?? Number.NaN) + MAX_SLOWER_MS);
      checks.push({
        name: `${endpoint}: CPU ${q}`,
        value: c[q],
        limit:
          live === null
            ? `≤ ${own} ms`
            : `≤ ${own} ms, and ≤ live + ${MAX_SLOWER_MS} (${l?.[q] ?? "no data"} + ${MAX_SLOWER_MS})`,
        pass: c[q] <= max, // false when either is NaN
      });
    }
  }
  return {
    checks,
    pass: checks.every((x) => x.pass),
    broken: checks.some((x) => !x.pass && x.short !== true),
  };
}
