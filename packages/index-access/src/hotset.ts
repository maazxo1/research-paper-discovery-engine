/**
 * The hot set (doc 04 §2.3, normative): projection, centroids and feature chunks, kept in
 * isolate memory once loaded. Loading it all at once costs ~20–27 ms CPU, so it is staged:
 *
 *   1. The first request loads proj + centroids (+ the LTR model, once it exists) and at most
 *      2 feature chunks its candidates need.
 *   2. Each later request loads at most 4 more missing chunks that its candidates need.
 *
 * Until a chunk is loaded, its documents have no feature values and the response carries
 * `degraded: ["warming"]`. Concurrent requests share in-flight loads.
 */
import {
  type Centroids,
  FEATURE_SHIFT,
  FeatureChunk,
  type Projection,
  paths,
  readCentroids,
  readProjection,
} from "@rpde/index-format";
import type { IndexHandle } from "./open.js";
import type { AssetSource } from "./source.js";

export const FIRST_REQUEST_CHUNKS = 2;
export const LATER_REQUEST_CHUNKS = 4;

export interface PrepareResult {
  /** Some needed chunk is still missing: the response must say `degraded: ["warming"]`. */
  readonly warming: boolean;
  /** Paths this call loaded (for `server-timing` and tests). */
  readonly loaded: readonly string[];
}

export class HotSet {
  private projection: Projection | null = null;
  private cents: Centroids | null = null;
  private stage1: Promise<void> | null = null;
  private readonly chunks = new Map<number, FeatureChunk>();
  private readonly inflight = new Map<number, Promise<void>>();

  constructor(
    readonly index: IndexHandle,
    private readonly source: AssetSource,
  ) {}

  get ready(): boolean {
    return this.projection !== null && this.cents !== null;
  }

  get proj(): Projection {
    if (this.projection === null) throw new Error("hot set: projection not loaded");
    return this.projection;
  }

  get centroids(): Centroids {
    if (this.cents === null) throw new Error("hot set: centroids not loaded");
    return this.cents;
  }

  get loadedChunks(): number {
    return this.chunks.size;
  }

  /** The feature chunk of `doc`, or null while it is not loaded. */
  chunkOf(doc: number): FeatureChunk | null {
    return this.chunks.get(doc >>> FEATURE_SHIFT) ?? null;
  }

  /**
   * Make sure stage 1 is loaded, then load up to the stage's quota of the chunks that
   * `docs` need. Call once per request with the request's candidate doc ids.
   */
  async prepare(docs: Iterable<number> = []): Promise<PrepareResult> {
    const loaded: string[] = [];
    const first = !this.ready;
    if (first) {
      this.stage1 ??= this.loadStage1(loaded).catch((e: unknown) => {
        this.stage1 = null; // allow a later request to retry
        throw e;
      });
      await this.stage1;
    }
    const need = new Set<number>();
    for (const d of docs) need.add(d >>> FEATURE_SHIFT);
    const nChunks = this.index.manifest.features.n_chunks;
    const missing = [...need]
      .filter((c) => c < nChunks && !this.chunks.has(c))
      .sort((a, b) => a - b);
    const quota = first ? FIRST_REQUEST_CHUNKS : LATER_REQUEST_CHUNKS;
    await Promise.all(missing.slice(0, quota).map((c) => this.loadChunk(c, loaded)));
    const warming = [...need].some((c) => c < nChunks && !this.chunks.has(c));
    return { warming, loaded };
  }

  private async loadStage1(loaded: string[]): Promise<void> {
    const v = this.index.v;
    const [p, c] = await Promise.all([
      this.required(paths.proj(v)),
      this.required(paths.centroids(v)),
    ]);
    this.projection = readProjection(p);
    this.cents = readCentroids(c);
    loaded.push(paths.proj(v), paths.centroids(v));
    const m = this.index.manifest;
    if (this.cents.k !== m.vector.k || this.projection.projDim !== m.vector.proj_dim) {
      throw new Error("hot set: vector files do not match the manifest");
    }
  }

  private loadChunk(c: number, loaded: string[]): Promise<void> {
    let p = this.inflight.get(c);
    if (p === undefined) {
      const path = paths.feature(this.index.v, c);
      p = this.required(path)
        .then((bytes) => {
          this.chunks.set(c, new FeatureChunk(bytes));
          loaded.push(path);
        })
        .finally(() => this.inflight.delete(c));
      this.inflight.set(c, p);
    }
    return p;
  }

  private async required(path: string): Promise<Uint8Array> {
    const bytes = await this.source.get(path);
    if (bytes === null) throw new Error(`hot set: ${path} is missing`);
    return bytes;
  }
}
