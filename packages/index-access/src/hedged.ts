/**
 * Bounded tail latency for reads of immutable index files over the network (the browser).
 *
 * A static file usually arrives in tens of milliseconds, but now and then one request stalls
 * for many seconds (measured: 1 search in 400 took 26 s, all of it one asset read;
 * docs/results/cloudflare-exit-check.md). Index files never change within a version, so a
 * second request for the same file is always safe. This is the "hedged request" of Dean and
 * Barroso, "The Tail at Scale" (CACM 2013):
 *
 * - if the first request has not finished after `hedgeAfterMs`, a second one starts, and
 *   whichever finishes first wins (the other is aborted);
 * - a network error or a 5xx starts the second request at once;
 * - after `timeoutMs` everything is aborted and the read fails, so a search reports a partial
 *   result instead of hanging.
 *
 * The body is read inside each attempt, so a stall while streaming the body is covered too.
 * At most two requests are made per file.
 */
import type { FetchLike } from "./source.js";

/** The parts of the web platform's AbortSignal this uses. */
export interface AbortSignalLike {
  readonly aborted: boolean;
  addEventListener(type: "abort", listener: () => void): void;
}

/**
 * Timers and AbortController, which every target runtime (browsers, workerd, Node 22) has.
 * This package compiles without DOM or Node types on purpose, so it reads them from
 * `globalThis` through this narrow type. They are looked up at each call (test fake timers
 * replace them).
 */
const platform = globalThis as unknown as {
  setTimeout(handler: () => void, ms: number): unknown;
  clearTimeout(id: unknown): void;
  AbortController: new () => { readonly signal: AbortSignalLike; abort(): void };
};

export interface HedgeOptions {
  /** Start the second request after this long without an answer. */
  readonly hedgeAfterMs: number;
  /** Give up after this long. */
  readonly timeoutMs: number;
}

/** The browser's policy: about 99.5% of reads finish well inside 1.5 s (same measurement). */
export const BROWSER_HEDGE: HedgeOptions = { hedgeAfterMs: 1500, timeoutMs: 8000 };

/** The part of `fetch` this needs (the browser's and Node's `fetch` both fit). */
export type AbortableFetch = (
  url: string,
  init: { signal: AbortSignalLike },
) => Promise<{
  readonly ok: boolean;
  readonly status: number;
  arrayBuffer(): Promise<ArrayBuffer>;
}>;

export class AssetTimeoutError extends Error {
  constructor(
    readonly url: string,
    readonly ms: number,
  ) {
    super(`reading ${url} took longer than ${ms} ms`);
    this.name = "AssetTimeoutError";
  }
}

interface Read {
  readonly ok: boolean;
  readonly status: number;
  readonly bytes: ArrayBuffer;
}

const EMPTY = new ArrayBuffer(0);

export function hedgedFetcher(
  fetchFn: AbortableFetch,
  opts: HedgeOptions = BROWSER_HEDGE,
): FetchLike {
  return {
    fetch: (url) =>
      new Promise((resolve, reject) => {
        const controllers: { readonly signal: AbortSignalLike; abort(): void }[] = [];
        let settled = false;
        let failed = 0;
        let lastError: unknown = null;

        const finish = (outcome: () => void) => {
          if (settled) return;
          settled = true;
          platform.clearTimeout(hedgeTimer);
          platform.clearTimeout(deadline);
          for (const c of controllers) c.abort();
          outcome();
        };

        const attempt = () => {
          if (settled || controllers.length >= 2) return;
          const c = new platform.AbortController();
          controllers.push(c);
          const read = async (): Promise<Read> => {
            const res = await fetchFn(url, { signal: c.signal });
            return {
              ok: res.ok,
              status: res.status,
              bytes: res.ok ? await res.arrayBuffer() : EMPTY,
            };
          };
          read().then(
            (r) => {
              if (r.status >= 500) {
                lastError = new Error(`status ${r.status}`);
                onFailure(r);
                return;
              }
              finish(() =>
                resolve({ ok: r.ok, status: r.status, arrayBuffer: async () => r.bytes }),
              );
            },
            (e: unknown) => {
              lastError = e;
              onFailure(null);
            },
          );
        };

        // A failed attempt starts the other one at once; when both have failed, the read fails
        // (with the last 5xx response if there was one, so the caller sees the status).
        const onFailure = (r: Read | null) => {
          if (settled) return;
          failed++;
          if (controllers.length < 2) {
            attempt();
          } else if (failed >= 2) {
            finish(() =>
              r !== null
                ? resolve({ ok: false, status: r.status, arrayBuffer: async () => EMPTY })
                : reject(lastError),
            );
          }
        };

        const hedgeTimer = platform.setTimeout(attempt, opts.hedgeAfterMs);
        const deadline = platform.setTimeout(
          () => finish(() => reject(new AssetTimeoutError(url, opts.timeoutMs))),
          opts.timeoutMs,
        );
        attempt();
      }),
  };
}
