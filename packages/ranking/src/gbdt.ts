/**
 * Flattened gradient-boosted decision trees with **LightGBM's numerical-split semantics**, so
 * a model trained in Python scores identically here (parity gate |Δ| < 1e-6, doc 06 §5.3).
 *
 * LightGBM (`Tree::NumericalDecision`): per split node, `missing_type` is None, Zero or NaN.
 *   - NaN input with missing_type != NaN is treated as 0.
 *   - missing_type Zero: a zero (|x| ≤ 1e-35) goes the default direction.
 *   - missing_type NaN: a NaN goes the default direction.
 *   - otherwise: left iff x ≤ threshold.
 * Thresholds and leaf values are float64, as LightGBM stores them, so no split flips at a
 * boundary. Layout: struct-of-arrays over all nodes of all trees; a node with feature < 0 is
 * a leaf. Spec: docs/06-search-ranking.md §5.3, ADR-005.
 */

export const MissingType = { none: 0, zero: 1, nan: 2 } as const;
export type MissingType = (typeof MissingType)[keyof typeof MissingType];

const ZERO_THRESHOLD = 1e-35;

export interface FlatForest {
  readonly nFeatures: number;
  /** Root node index of each tree. */
  readonly roots: Int32Array;
  /** Split feature per node, or -1 for leaves. */
  readonly feature: Int16Array;
  readonly threshold: Float64Array;
  readonly left: Int32Array;
  readonly right: Int32Array;
  /** 1 if the default (missing) direction is left. */
  readonly defaultLeft: Uint8Array;
  /** `MissingType` per split node. */
  readonly missing: Uint8Array;
  /** Leaf output; for split nodes, LightGBM's `internal_value` (used for contributions). */
  readonly value: Float64Array;
}

/** One step down from split node `n` for input value `v` (LightGBM semantics). */
function next(f: FlatForest, n: number, v: number): number {
  const mt = f.missing[n] as number;
  let x = v;
  if (mt !== MissingType.nan && Number.isNaN(x)) x = 0;
  const isDefault =
    (mt === MissingType.zero && Math.abs(x) <= ZERO_THRESHOLD) ||
    (mt === MissingType.nan && Number.isNaN(x));
  const goLeft = isDefault ? f.defaultLeft[n] === 1 : x <= (f.threshold[n] as number);
  return goLeft ? (f.left[n] as number) : (f.right[n] as number);
}

/** Scores one feature vector. Returns the raw ensemble sum. */
export function predict(f: FlatForest, x: ArrayLike<number>, xOff = 0): number {
  let sum = 0;
  for (let t = 0; t < f.roots.length; t++) {
    let n = f.roots[t] as number;
    let feat = f.feature[n] as number;
    while (feat >= 0) {
      n = next(f, n, x[xOff + feat] as number);
      feat = f.feature[n] as number;
    }
    sum += f.value[n] as number;
  }
  return sum;
}

/**
 * Scores `count` row-major feature vectors (`nFeatures` each) from `xs` into `out`.
 * Returns the number of tree nodes visited (work units, for the CPU governor).
 */
export function predictBatch(
  f: FlatForest,
  xs: Float64Array,
  count: number,
  out: Float64Array,
): number {
  let visited = 0;
  const { roots, feature, nFeatures, threshold, left, right, defaultLeft, missing, value } = f;
  const nTrees = roots.length;
  for (let d = 0; d < count; d++) {
    const off = d * nFeatures;
    let sum = 0;
    for (let t = 0; t < nTrees; t++) {
      let n = roots[t] as number;
      let feat = feature[n] as number;
      while (feat >= 0) {
        visited++;
        // `next`, written out: a call per node costs most of the time until V8 has optimised
        // it, and a new isolate ranks its first searches before that. A test compares the two.
        const v = xs[off + feat] as number;
        const mt = missing[n] as number;
        let goLeft: boolean;
        if (Number.isNaN(v)) {
          goLeft = mt === MissingType.none ? 0 <= (threshold[n] as number) : defaultLeft[n] === 1;
        } else if (mt === MissingType.zero && Math.abs(v) <= ZERO_THRESHOLD) {
          goLeft = defaultLeft[n] === 1;
        } else {
          goLeft = v <= (threshold[n] as number);
        }
        n = (goLeft ? left[n] : right[n]) as number;
        feat = feature[n] as number;
      }
      sum += value[n] as number;
    }
    out[d] = sum;
  }
  return visited;
}

/**
 * Per-feature contributions by path attribution (Saabas): walking each tree, the change in
 * node value at a split is credited to the split's feature. Contributions plus the sum of
 * root values equal `predict` exactly. Used by `explain=true` (doc 06 §12).
 */
export function contributions(f: FlatForest, x: ArrayLike<number>, xOff = 0): Float64Array {
  const c = new Float64Array(f.nFeatures + 1); // last slot: bias (sum of root values)
  for (let t = 0; t < f.roots.length; t++) {
    let n = f.roots[t] as number;
    c[f.nFeatures] = (c[f.nFeatures] as number) + (f.value[n] as number);
    let feat = f.feature[n] as number;
    while (feat >= 0) {
      const child = next(f, n, x[xOff + feat] as number);
      c[feat] = (c[feat] as number) + (f.value[child] as number) - (f.value[n] as number);
      n = child;
      feat = f.feature[n] as number;
    }
  }
  return c;
}

// ---- LightGBM `dump_model()` import -------------------------------------------------------

interface LgbLeaf {
  readonly leaf_value: number;
}
interface LgbSplit {
  readonly split_feature: number;
  readonly threshold: number;
  readonly decision_type: string;
  readonly default_left: boolean;
  readonly missing_type: string;
  readonly internal_value: number;
  readonly left_child: LgbNode;
  readonly right_child: LgbNode;
}
type LgbNode = LgbLeaf | LgbSplit;

export interface LightGbmDump {
  readonly feature_names: readonly string[];
  readonly tree_info: readonly { readonly tree_structure: LgbNode }[];
  readonly objective?: string;
  readonly average_output?: boolean;
}

const MISSING: Record<string, MissingType> = {
  None: MissingType.none,
  Zero: MissingType.zero,
  NaN: MissingType.nan,
};

/**
 * Flattens `booster.dump_model(num_iteration=best)`. The dump must come from the best
 * iteration: it does not record early stopping (Vespa's LightGBM notes). Only numerical
 * `<=` splits are supported; anything else is an error, never a silent misprediction.
 */
export function fromLightGbmDump(dump: LightGbmDump): FlatForest {
  if (dump.average_output === true)
    throw new Error("averaged (random forest) models are not supported");
  const feature: number[] = [];
  const threshold: number[] = [];
  const left: number[] = [];
  const right: number[] = [];
  const defaultLeft: number[] = [];
  const missing: number[] = [];
  const value: number[] = [];
  const nFeatures = dump.feature_names.length;

  const add = (node: LgbNode): number => {
    const i = feature.length;
    feature.push(-1);
    threshold.push(0);
    left.push(-1);
    right.push(-1);
    defaultLeft.push(0);
    missing.push(0);
    value.push(0);
    if ("leaf_value" in node) {
      value[i] = node.leaf_value;
      return i;
    }
    if (node.decision_type !== "<=") {
      throw new Error(`unsupported split decision ${node.decision_type} (categorical?)`);
    }
    const mt = MISSING[node.missing_type];
    if (mt === undefined) throw new Error(`unknown missing_type ${node.missing_type}`);
    if (!(node.split_feature >= 0 && node.split_feature < nFeatures)) {
      throw new RangeError(`split feature ${node.split_feature} outside 0..${nFeatures - 1}`);
    }
    feature[i] = node.split_feature;
    threshold[i] = node.threshold;
    defaultLeft[i] = node.default_left ? 1 : 0;
    missing[i] = mt;
    value[i] = node.internal_value;
    left[i] = add(node.left_child);
    right[i] = add(node.right_child);
    return i;
  };
  const roots = dump.tree_info.map((t) => add(t.tree_structure));
  return {
    nFeatures,
    roots: Int32Array.from(roots),
    feature: Int16Array.from(feature),
    threshold: Float64Array.from(threshold),
    left: Int32Array.from(left),
    right: Int32Array.from(right),
    defaultLeft: Uint8Array.from(defaultLeft),
    missing: Uint8Array.from(missing),
    value: Float64Array.from(value),
  };
}
