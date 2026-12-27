/** The pure half of the load test: when searches start, and the pass rule (ADR-060). */

export interface Shot {
  /** When it should have started and when it ended, in ms from the start of the run. */
  readonly due: number;
  readonly end: number;
  /** The first search of a visit, which also reads the manifest and the centroids. */
  readonly first: boolean;
  readonly error: string | null;
  readonly degraded: readonly string[];
  readonly calls: readonly { readonly path: string; readonly ok: boolean; readonly ms: number }[];
}

/** Start times of `rate` searches a second for `seconds`, whatever the server does. */
export function schedule(rate: number, seconds: number): number[] {
  return Array.from({ length: Math.floor(rate * seconds) }, (_, i) => (i * 1000) / rate);
}

export function percentile(values: readonly number[], p: number): number | null {
  if (values.length === 0) return null;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.max(0, Math.ceil(p * s.length) - 1)] ?? null;
}

export const LIMITS = { searchP95Ms: 1500, callP95Ms: 600 } as const;

const spread = (ms: readonly number[]) => ({
  n: ms.length,
  p50: Math.round(percentile(ms, 0.5) ?? 0),
  p95: Math.round(percentile(ms, 0.95) ?? 0),
  p99: Math.round(percentile(ms, 0.99) ?? 0),
});

export function summarise(shots: readonly Shot[]) {
  // From the due time: waiting behind a slow server counts (an open workload, as in k6).
  const wait = (s: Shot) => s.end - s.due;
  const done = shots.filter((s) => s.error === null);
  const paths = [...new Set(shots.flatMap((s) => s.calls.map((c) => c.path)))].sort();
  const calls = Object.fromEntries(
    paths.map((p) => [
      p,
      spread(shots.flatMap((s) => s.calls.filter((c) => c.path === p && c.ok).map((c) => c.ms))),
    ]),
  );
  const later = spread(done.filter((s) => !s.first).map(wait));
  const failed = shots.filter((s) => s.error !== null || s.calls.some((c) => !c.ok)).length;
  const broken: string[] = [];
  if (shots.length === 0) broken.push("nothing was sent");
  if (failed > 0) broken.push(`${failed} failed searches`);
  if (later.p95 > LIMITS.searchP95Ms) broken.push(`later searches: p95 ${later.p95} ms`);
  for (const [p, c] of Object.entries(calls)) {
    if (c.p95 > LIMITS.callP95Ms) broken.push(`${p}: p95 ${c.p95} ms`);
  }
  return {
    searches: shots.length,
    failed,
    degraded: shots.filter((s) => s.degraded.length > 0).length,
    first_search_ms: spread(done.filter((s) => s.first).map(wait)),
    later_search_ms: later,
    server_ms: calls,
    broken,
  };
}
