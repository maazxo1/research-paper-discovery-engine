/**
 * The hot set (doc 04 §2.3, normative): files a Worker isolate reads once and keeps in
 * memory. Each loads on first use, whole or not at all, so an answer never depends on which
 * papers an isolate happens to know. Concurrent requests share a load; a failed one is
 * retried by the next request.
 */
import {
  type Centroids,
  CoreFeatures,
  ImpactFeatures,
  type LtrModel,
  paths,
  readCentroids,
  readModel,
} from "@rpde/index-format";
import type { IndexHandle } from "./open.js";
import type { AssetSource } from "./source.js";

/** A value loaded at most once at a time and kept once loaded. */
class Once<T> {
  value: T | null = null;
  private loading: Promise<T> | null = null;

  constructor(private readonly load: () => Promise<T>) {}

  get(): Promise<T> {
    if (this.value !== null) return Promise.resolve(this.value);
    this.loading ??= this.load()
      .then((v) => {
        this.value = v;
        return v;
      })
      .finally(() => {
        this.loading = null;
      });
    return this.loading;
  }
}

export class HotSet {
  private readonly cents = new Once(() => this.readCentroids());
  private readonly core = new Once(() => this.readCore());
  private readonly impact = new Once(async () =>
    this.sized(new ImpactFeatures(await this.required(paths.featureImpact(this.index.v)))),
  );
  private ltr: LtrModel | null = null;
  private ltrLoad: Promise<LtrModel | null> | null = null;
  /** Set when the deployed model contradicts the manifest: fixed only by a new deploy. */
  private ltrRejected: string | null = null;

  constructor(
    readonly index: IndexHandle,
    private readonly source: AssetSource,
  ) {}

  get ready(): boolean {
    return this.cents.value !== null;
  }

  get centroids(): Centroids {
    if (this.cents.value === null) throw new Error("hot set: centroids not loaded");
    return this.cents.value;
  }

  /** What filters and ranking know about every paper; null until `loadFeatures` is done. */
  get features(): CoreFeatures | null {
    return this.core.value;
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

  /** Loads the centroids, for a search retrieved here. */
  async prepare(): Promise<void> {
    await this.cents.get();
  }

  loadFeatures(): Promise<CoreFeatures> {
    return this.core.get();
  }

  /** Columns only the "influential now" and "seminal" orders need. */
  loadImpact(): Promise<ImpactFeatures> {
    return this.impact.get();
  }

  private async readCentroids(): Promise<Centroids> {
    const cents = readCentroids(await this.required(paths.centroids(this.index.v)));
    const m = this.index.manifest;
    if (cents.k !== m.vector.k || cents.dim !== m.vector.dim) {
      throw new Error("hot set: vector files do not match the manifest");
    }
    return cents;
  }

  private async readCore(): Promise<CoreFeatures> {
    const { v, manifest } = this.index;
    const bytes = await this.required(paths.featureCore(v));
    return this.sized(new CoreFeatures(bytes, manifest.features.subfield_fields));
  }

  private sized<T extends { readonly count: number }>(f: T): T {
    const want = this.index.manifest.corpus.n_docs;
    if (f.count !== want) throw new Error(`hot set: features of ${f.count} papers, not ${want}`);
    return f;
  }

  private async required(path: string): Promise<Uint8Array> {
    const bytes = await this.source.get(path);
    if (bytes === null) throw new Error(`hot set: ${path} is missing`);
    return bytes;
  }
}
