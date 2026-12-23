import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  type AbortableFetch,
  type AbortSignalLike,
  AssetTimeoutError,
  hedgedFetcher,
} from "../src/hedged.js";

const OPTS = { hedgeAfterMs: 100, timeoutMs: 1000 };

interface Pending {
  readonly signal: AbortSignalLike;
  respond(status: number, body?: string): void;
  fail(e: Error): void;
}

/** A fake fetch whose responses the test releases by hand. */
function fakeFetch() {
  const calls: Pending[] = [];
  const fn: AbortableFetch = (_url, { signal }) =>
    new Promise((resolve, reject) => {
      signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      calls.push({
        signal,
        respond: (status, body = "") =>
          resolve({
            ok: status >= 200 && status < 300,
            status,
            arrayBuffer: async () => new TextEncoder().encode(body).buffer as ArrayBuffer,
          }),
        fail: (e) => reject(e),
      });
    });
  return { fn, calls };
}

const text = async (p: ReturnType<ReturnType<typeof hedgedFetcher>["fetch"]>) => {
  const r = await p;
  return { status: r.status, body: new TextDecoder().decode(await r.arrayBuffer()) };
};

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

describe("hedgedFetcher", () => {
  it("makes one request when the answer is fast", async () => {
    const f = fakeFetch();
    const p = text(hedgedFetcher(f.fn, OPTS).fetch("/idx/a"));
    f.calls[0]?.respond(200, "a");
    expect(await p).toEqual({ status: 200, body: "a" });
    await vi.advanceTimersByTimeAsync(5000);
    expect(f.calls).toHaveLength(1);
  });

  it("hedges a stalled request and takes whichever answers first", async () => {
    const f = fakeFetch();
    const p = text(hedgedFetcher(f.fn, OPTS).fetch("/idx/a"));
    await vi.advanceTimersByTimeAsync(99);
    expect(f.calls).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(f.calls).toHaveLength(2);
    f.calls[1]?.respond(200, "second");
    expect(await p).toEqual({ status: 200, body: "second" });
    expect(f.calls[0]?.signal.aborted).toBe(true);
  });

  it("retries a 5xx at once, without waiting for the hedge delay", async () => {
    const f = fakeFetch();
    const p = text(hedgedFetcher(f.fn, OPTS).fetch("/idx/a"));
    f.calls[0]?.respond(503);
    await vi.advanceTimersByTimeAsync(0);
    expect(f.calls).toHaveLength(2);
    f.calls[1]?.respond(200, "ok");
    expect(await p).toEqual({ status: 200, body: "ok" });
  });

  it("does not retry a 404: the file does not exist", async () => {
    const f = fakeFetch();
    const p = text(hedgedFetcher(f.fn, OPTS).fetch("/idx/missing"));
    f.calls[0]?.respond(404);
    expect((await p).status).toBe(404);
    await vi.advanceTimersByTimeAsync(5000);
    expect(f.calls).toHaveLength(1);
  });

  it("returns the last 5xx when both requests fail with one, and rethrows network errors", async () => {
    const f = fakeFetch();
    const p = text(hedgedFetcher(f.fn, OPTS).fetch("/idx/a"));
    f.calls[0]?.respond(502);
    await vi.advanceTimersByTimeAsync(0);
    f.calls[1]?.respond(503);
    expect((await p).status).toBe(503);

    const g = fakeFetch();
    const q = hedgedFetcher(g.fn, OPTS).fetch("/idx/b");
    g.calls[0]?.fail(new TypeError("network down"));
    await vi.advanceTimersByTimeAsync(0);
    g.calls[1]?.fail(new TypeError("still down"));
    await expect(q).rejects.toThrow("still down");
  });

  it("covers a stall while the body streams", async () => {
    let n = 0;
    const fn: AbortableFetch = async () => {
      const i = n++;
      return {
        ok: true,
        status: 200,
        arrayBuffer: () =>
          i === 0
            ? new Promise<ArrayBuffer>(() => {}) // the first body never finishes
            : Promise.resolve(new TextEncoder().encode("b").buffer as ArrayBuffer),
      };
    };
    const p = text(hedgedFetcher(fn, OPTS).fetch("/idx/a"));
    await vi.advanceTimersByTimeAsync(100);
    expect(await p).toEqual({ status: 200, body: "b" });
  });

  it("gives up after the timeout and aborts both requests", async () => {
    const f = fakeFetch();
    const p = hedgedFetcher(f.fn, OPTS).fetch("/idx/a");
    const done = expect(p).rejects.toBeInstanceOf(AssetTimeoutError);
    await vi.advanceTimersByTimeAsync(1000);
    await done;
    expect(f.calls.map((c) => c.signal.aborted)).toEqual([true, true]);
  });
});
