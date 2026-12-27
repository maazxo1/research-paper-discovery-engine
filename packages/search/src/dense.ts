/**
 * Dense retrieval over the base index (doc 04 §8, doc 06 §3.2, ADR-027).
 *
 *   probe   score every centroid with the float query: (C[c] · q) × scale[c]; take the best
 *           `minProbes` clusters, then up to `maxProbes` while they are close enough to the
 *           best one (SPANN's query-aware rule) and the read and byte budgets allow
 *   read    one cluster file per probe (sign codes only, sizes known from first_doc)
 *   score   asymmetric: Σ q[i] over the set bits of each candidate's 1024-bit code, through a
 *           per-query lookup table of 128 × 256 partial sums (128 lookups per candidate)
 *
 * The ranking matches the pipeline's `ivf_search` (pipeline/src/rpde_pipeline/vectors.py), which
 * the build gate measures; a shared fixture keeps the two in step.
 */
import type { AssetSource, IndexHandle } from "@rpde/index-access";
import {
  type Centroids,
  ClusterReader,
  CODE_BYTES,
  clusterFileBytes,
  paths,
} from "@rpde/index-format";
import { TopK } from "@rpde/ranking";

export const DEFAULT_TOP = 100;
/** Cluster-file bytes one search may read (doc 04 §2.1). */
export const DEFAULT_MAX_CLUSTER_BYTES = 750 * 1024;

export interface ProbeOptions {
  /** Always probed (when reads allow). Default: the manifest's `nprobe_default`. */
  readonly minProbes: number;
  /** Upper bound. Default: the manifest's `nprobe_max`. */
  readonly maxProbes: number;
  /** Asset reads left for cluster files in wave A (hard cap). */
  readonly maxReads: number;
  /** Cluster-file bytes allowed for probes past `minProbes`. */
  readonly maxBytes: number;
  /**
   * Past `minProbes`, a cluster is opened only while its distance to the query (1 - score) is
   * at most (1 + `slack`) times the nearest cluster's (SPANN, Chen et al. 2021, eq. 3; ADR-048).
   * An easy query, near one cluster, reads less. Default: no limit.
   */
  readonly slack?: number;
}

export interface ProbePlan {
  /** Cluster ids in descending centroid score. */
  readonly clusters: readonly number[];
  /** Total bytes of their files. */
  readonly bytes: number;
}

/** Centroid scores for every cluster (float64, one per cluster). */
export function centroidScores(cents: Centroids, q: Float32Array): Float64Array {
  const { k, dim, c, scale } = cents;
  if (q.length !== dim) throw new RangeError(`dense: query has ${q.length} dims, index ${dim}`);
  const out = new Float64Array(k);
  for (let j = 0, at = 0; j < k; j++, at += dim) {
    let s = 0;
    for (let i = 0; i < dim; i++) s += (c[at + i] as number) * (q[i] as number);
    out[j] = s * (scale[j] as number);
  }
  return out;
}

/** The probe set: best clusters first, ties broken by the lower cluster id. */
export function chooseProbes(cents: Centroids, q: Float32Array, o: ProbeOptions): ProbePlan {
  const scores = centroidScores(cents, q);
  const limit = Math.max(0, Math.min(o.maxProbes, o.maxReads, cents.k));
  if (limit === 0) return { clusters: [], bytes: 0 };
  const best = new TopK(limit);
  // TopK keeps the earlier-inserted item on ties, so ascending ids give the lower id priority.
  for (let j = 0; j < cents.k; j++) best.push(j, scores[j] as number);
  const ranked = sortDesc(best);
  const clusters: number[] = [];
  let bytes = 0;
  const nearest = Math.max(0, 1 - (scores[ranked[0] as number] as number));
  const reach = o.slack === undefined ? Number.POSITIVE_INFINITY : (1 + o.slack) * nearest;
  for (const j of ranked) {
    if (clusters.length >= o.minProbes && 1 - (scores[j] as number) > reach) break;
    const size = clusterFileBytes(
      (cents.firstDoc[j + 1] as number) - (cents.firstDoc[j] as number),
    );
    if (clusters.length >= o.minProbes && bytes + size > o.maxBytes) break;
    clusters.push(j);
    bytes += size;
  }
  return { clusters, bytes };
}

/**
 * Asymmetric code scorer for one query: `table[j·256 + b]` is the sum of q[8j + bit] over the
 * set bits of byte value b at code byte j. Built in 128 × 255 additions.
 */
export class CodeScorer {
  private readonly table = new Float64Array(CODE_BYTES * 256);

  constructor(q: Float32Array) {
    if (q.length !== CODE_BYTES * 8) {
      throw new RangeError(`dense: query has ${q.length} dims, codes ${CODE_BYTES * 8}`);
    }
    const t = this.table;
    for (let j = 0; j < CODE_BYTES; j++) {
      const base = j * 256;
      for (let b = 1; b < 256; b++) {
        const low = b & -b; // lowest set bit
        t[base + b] =
          (t[base + (b ^ low)] as number) + (q[8 * j + (31 - Math.clz32(low))] as number);
      }
    }
  }

  /** Score of the code at byte offset `at` of `codes`. */
  score(codes: Uint8Array, at: number): number {
    const t = this.table;
    let s = 0;
    for (let j = 0; j < CODE_BYTES; j++) s += t[(j << 8) | (codes[at + j] as number)] as number;
    return s;
  }
}

export interface DenseOptions extends Partial<ProbeOptions> {
  readonly top?: number;
  /** Documents rejected here never enter the results (filters). */
  readonly accept?: (doc: number) => boolean;
}

export interface DenseResult {
  /** Best first; ties by ascending doc id. */
  readonly ids: Uint32Array;
  readonly scores: Float64Array;
  readonly stats: {
    readonly probes: number;
    readonly candidates: number;
    readonly bytes: number;
    /** Probed cluster files that were missing (skipped, not fatal). */
    readonly missing: number;
  };
}

export async function searchDense(
  source: AssetSource,
  handle: IndexHandle,
  cents: Centroids,
  q: Float32Array,
  opts: DenseOptions = {},
): Promise<DenseResult> {
  const m = handle.manifest.vector;
  const plan = chooseProbes(cents, q, {
    minProbes: opts.minProbes ?? m.nprobe_default,
    maxProbes: opts.maxProbes ?? m.nprobe_max,
    maxReads: opts.maxReads ?? m.nprobe_max,
    maxBytes: opts.maxBytes ?? DEFAULT_MAX_CLUSTER_BYTES,
    ...(opts.slack === undefined ? {} : { slack: opts.slack }),
  });
  const files = await Promise.all(plan.clusters.map((c) => source.get(paths.cluster(handle.v, c))));
  const scorer = new CodeScorer(q);
  const top = new TopK(opts.top ?? DEFAULT_TOP);
  let candidates = 0;
  let missing = 0;
  for (const [i, c] of plan.clusters.entries()) {
    const bytes = files[i];
    if (bytes === null || bytes === undefined) {
      missing++;
      continue;
    }
    const r = new ClusterReader(bytes);
    const first = cents.firstDoc[c] as number;
    if (first + r.n !== cents.firstDoc[c + 1]) {
      throw new Error(`dense: cluster ${c} holds ${r.n} docs, centroids say otherwise`);
    }
    const codes = new Uint8Array(r.codes.buffer, r.codes.byteOffset, r.codes.byteLength);
    for (let d = 0; d < r.n; d++) {
      const doc = first + d;
      if (opts.accept !== undefined && !opts.accept(doc)) continue;
      candidates++;
      top.push(doc, scorer.score(codes, d * CODE_BYTES));
    }
  }
  const { ids, scores } = top.sorted();
  const order = Array.from(ids, (_, i) => i).sort(
    (a, b) =>
      (scores[b] as number) - (scores[a] as number) || (ids[a] as number) - (ids[b] as number),
  );
  return {
    ids: Uint32Array.from(order, (i) => ids[i] as number),
    scores: Float64Array.from(order, (i) => scores[i] as number),
    stats: { probes: plan.clusters.length, candidates, bytes: plan.bytes, missing },
  };
}

function sortDesc(t: TopK): number[] {
  const { ids, scores } = t;
  return Array.from({ length: t.size }, (_, i) => i)
    .sort(
      (a, b) =>
        (scores[b] as number) - (scores[a] as number) || (ids[a] as number) - (ids[b] as number),
    )
    .map((i) => ids[i] as number);
}
