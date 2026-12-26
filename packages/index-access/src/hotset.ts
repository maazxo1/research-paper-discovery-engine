/**
 * The hot set (doc 04 §2.3, normative): centroids and feature chunks, kept in
 * isolate memory once loaded. Loading it all at once costs ~20–27 ms CPU, so it is staged:
 *
 *   1. The first request loads the centroids and at most 2 feature chunks its candidates
 *      need; the rank step also loads the LTR model (`loadModel`), once per isolate.
 *   2. Each later request loads at most 4 more missing chunks that its candidates need.
 *
 * Until a chunk is loaded, its documents have no feature values and the response carries
 * `degraded: ["warming"]`. Concurrent requests share in-flight loads.
 */
import {
  type Centroids,
  FEATURE_SHIFT,
  FeatureChunk,
  type LtrModel,
  PriorLevels,
  paths,
  readCentroids,
  readModel,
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
  private cents: Centroids | null = null;
  private stage1: Promise<void> | null = null;
  private readonly chunks = new Map<number, FeatureChunk>();
  private readonly inflight = new Map<number, Promise<void>>();
  private levels: PriorLevels | null = null;
  private levelsLoad: Promise<PriorLevels> | null = null;
  private ltr: LtrModel | null = null;
  private ltrLoad: Promise<LtrModel | null> | null = null;
  /** Set when the deployed model contradicts the manifest: fixed only by a new deploy. */
  private ltrRejected: string | null = null;

  constructor(
    readonly index: IndexHandle,
    private readonly source: AssetSource,
  ) {}

  get ready(): boolean {
    return this.cents !== null;
  }

  get centroids(): Centroids {
    if (this.cents === null) throw new Error("hot set: centroids not loaded");
    return this.cents;
  }

  get loadedChunks(): number {
    return this.chunks.size;
  }

  /** The learned ranker, once `loadModel` has loaded it. */
  get model(): LtrModel | null {
    return this.ltr;
  }

  /** Why the deployed model was refused, if it was. */
  get modelRejected(): string | null {
    return this.ltrRejected;
  }

  /**
   * Loads `model/ltr.bin` once per isolate; null when the index ships no model or the file
   * contradicts the manifest (remembered: only a deploy can fix it). A read failure is not
   * remembered, so a later request retries.
   */
  loadModel(): Promise<LtrModel | null> {
    const want = this.index.manifest.ltr;
    if (want === undefined || this.ltrRejected !== null) return Promise.resolve(null);
    if (this.ltr !== null) return Promise.resolve(this.ltr);
    this.ltrLoad ??= this.required(paths.model(this.index.v))
      .then((bytes) => {
        const m = readModel(bytes);
        const problem =
          m.meta.modelVersion !== want.model_version
            ? `model ${m.meta.modelVersion} is not the manifest's ${want.model_version}`
            : m.forest.roots.length !== want.n_trees
              ? `model has ${m.forest.roots.length} trees, the manifest says ${want.n_trees}`
              : JSON.stringify(m.meta.features) !== JSON.stringify(want.features)
                ? "model features differ from the manifest's"
                : null;
        if (problem !== null) {
          this.ltrRejected = problem;
          return null;
        }
        this.ltr = m;
        return m;
      })
      .finally(() => {
        this.ltrLoad = null;
      });
    return this.ltrLoad;
  }

  /**
   * Loads the citation levels once per isolate, all of them; null when the index has none.
   * A failure rejects and is not remembered, so a later request retries.
   */
  loadPrior(): Promise<PriorLevels | null> {
    if (this.index.manifest.prior === undefined) return Promise.resolve(null);
    if (this.levels !== null) return Promise.resolve(this.levels);
    this.levelsLoad ??= this.required(paths.prior(this.index.v))
      .then((bytes) => {
        const p = new PriorLevels(bytes);
        const want = this.index.manifest.corpus.n_docs;
        if (p.n !== want) throw new Error(`hot set: ${p.n} citation levels for ${want} papers`);
        this.levels = p;
        return p;
      })
      .finally(() => {
        this.levelsLoad = null;
      });
    return this.levelsLoad;
  }

  /** The feature chunk of `doc`, or null while it is not loaded. */
  chunkOf(doc: number): FeatureChunk | null {
    return this.chunks.get(doc >>> FEATURE_SHIFT) ?? null;
  }

  /**
   * Make sure stage 1 is loaded, then load up to the stage's quota of the chunks that
   * `docs` need. Call once per request with the request's candidate doc ids.
   * `centroids: false` skips stage 1 for requests that only need features (the rank step of
   * a search the browser retrieved, ADR-031).
   */
  async prepare(
    docs: Iterable<number> = [],
    opts: { readonly centroids?: boolean } = {},
  ): Promise<PrepareResult> {
    const loaded: string[] = [];
    const first = this.chunks.size === 0 && this.inflight.size === 0;
    if (opts.centroids !== false && !this.ready) {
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
    const cents = readCentroids(await this.required(paths.centroids(v)));
    loaded.push(paths.centroids(v));
    const m = this.index.manifest;
    if (cents.k !== m.vector.k || cents.dim !== m.vector.dim) {
      throw new Error("hot set: vector files do not match the manifest");
    }
    this.cents = cents;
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
