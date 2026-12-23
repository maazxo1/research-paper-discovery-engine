/**
 * Where index bytes come from, and how many of them a request may read.
 *
 * The Worker reads from its static-assets binding, the browser over HTTP, tests from memory:
 * all three are an `AssetSource`. A search wraps its source in a `BudgetedSource`, which
 * enforces the per-search read budget of doc 06 §9 (≤ 22 reads, ≤ 1.6 MB; ADR-025).
 */

/** Paths are relative to the site root, as produced by `paths` in `@rpde/index-format`. */
export interface AssetSource {
  /** The file's bytes, or null when it does not exist. Throws on any other failure. */
  get(path: string): Promise<Uint8Array | null>;
}

export interface ReadLimits {
  readonly maxReads: number;
  readonly maxBytes: number;
}

/** Wave A + wave B of one search (doc 06 §9): at most 22 reads and 1.6 MB. */
export const SEARCH_READ_LIMITS: ReadLimits = {
  maxReads: 22,
  maxBytes: Math.round(1.6 * 1024 * 1024),
};

export class ReadBudgetError extends Error {
  constructor(
    readonly limit: "reads" | "bytes",
    readonly path: string,
  ) {
    super(`read budget exhausted (${limit}) at ${path}`);
    this.name = "ReadBudgetError";
  }
}

export class AssetReadError extends Error {
  constructor(
    readonly path: string,
    readonly status: number,
  ) {
    super(`reading ${path} failed with status ${status}`);
    this.name = "AssetReadError";
  }
}

/** Minimal shape of `fetch`, the Workers `Fetcher` and the browser's `window`. */
export interface FetchLike {
  fetch(url: string): Promise<{
    readonly ok: boolean;
    readonly status: number;
    arrayBuffer(): Promise<ArrayBuffer>;
  }>;
}

/**
 * A source backed by HTTP-style fetches. `origin` is prepended to every path: a placeholder
 * host for the Workers assets binding (it ignores the host), the site origin in the browser.
 */
export function fetchSource(fetcher: FetchLike, origin: string): AssetSource {
  const base = origin.endsWith("/") ? origin : `${origin}/`;
  return {
    async get(path) {
      const res = await fetcher.fetch(base + path);
      if (res.status === 404) return null;
      if (!res.ok) throw new AssetReadError(path, res.status);
      return new Uint8Array(await res.arrayBuffer());
    },
  };
}

/** An in-memory source (tests, and the builder's own verification). */
export function memorySource(files: Iterable<{ path: string; bytes: Uint8Array }>): AssetSource {
  const map = new Map<string, Uint8Array>();
  for (const f of files) map.set(f.path, f.bytes);
  return { get: async (path) => map.get(path) ?? null };
}

/**
 * Counts reads and bytes, and refuses to start a read beyond the budget. A read that is
 * already running when the byte limit is crossed still completes (its size is unknown in
 * advance); the next one is refused. Callers turn the error into `degraded: ["depth"]`.
 */
export class BudgetedSource implements AssetSource {
  private nReads = 0;
  private nBytes = 0;
  private readonly log: { path: string; bytes: number }[] = [];

  constructor(
    private readonly inner: AssetSource,
    readonly limits: ReadLimits = SEARCH_READ_LIMITS,
  ) {}

  get reads(): number {
    return this.nReads;
  }

  get bytes(): number {
    return this.nBytes;
  }

  /** Every read made through this source, in the order they were started. */
  get readLog(): readonly { path: string; bytes: number }[] {
    return this.log;
  }

  /** Whether `n` more reads may start now. */
  canRead(n = 1): boolean {
    return this.nReads + n <= this.limits.maxReads && this.nBytes < this.limits.maxBytes;
  }

  async get(path: string): Promise<Uint8Array | null> {
    if (this.nReads >= this.limits.maxReads) throw new ReadBudgetError("reads", path);
    if (this.nBytes >= this.limits.maxBytes) throw new ReadBudgetError("bytes", path);
    this.nReads++;
    const entry = { path, bytes: 0 };
    this.log.push(entry);
    const bytes = await this.inner.get(path);
    if (bytes !== null) {
      entry.bytes = bytes.length;
      this.nBytes += bytes.length;
    }
    return bytes;
  }
}
