/**
 * Flattened gradient-boosted decision tree ensemble (LightGBM-compatible semantics for
 * numerical splits: go left iff x <= threshold; NaN follows `defaultLeft`).
 * Layout: struct-of-arrays over all nodes of all trees; a node with feature < 0 is a leaf.
 * Spec: docs/06-search-ranking.md §5.3 and ADR-005.
 */
export interface FlatForest {
  readonly nFeatures: number;
  /** Root node index of each tree. */
  readonly roots: Int32Array;
  /** Split feature per node, or -1 for leaves. */
  readonly feature: Int16Array;
  readonly threshold: Float32Array;
  readonly left: Int32Array;
  readonly right: Int32Array;
  /** 1 if missing values go left. */
  readonly defaultLeft: Uint8Array;
  /** Leaf output (unused for internal nodes). */
  readonly value: Float32Array;
}

/** Scores one feature vector. Returns the raw ensemble sum. */
export function predict(f: FlatForest, x: Float64Array, xOff = 0): number {
  let sum = 0;
  const { roots, feature, threshold, left, right, defaultLeft, value } = f;
  for (let t = 0; t < roots.length; t++) {
    let n = roots[t] as number;
    let feat = feature[n] as number;
    while (feat >= 0) {
      const v = x[xOff + feat] as number;
      const goLeft = Number.isNaN(v) ? defaultLeft[n] === 1 : v <= (threshold[n] as number);
      n = goLeft ? (left[n] as number) : (right[n] as number);
      feat = feature[n] as number;
    }
    sum += value[n] as number;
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
  const { roots, feature, threshold, left, right, defaultLeft, value, nFeatures } = f;
  for (let d = 0; d < count; d++) {
    const off = d * nFeatures;
    let sum = 0;
    for (let t = 0; t < roots.length; t++) {
      let n = roots[t] as number;
      let feat = feature[n] as number;
      while (feat >= 0) {
        visited++;
        const v = xs[off + feat] as number;
        const goLeft = Number.isNaN(v) ? defaultLeft[n] === 1 : v <= (threshold[n] as number);
        n = goLeft ? (left[n] as number) : (right[n] as number);
        feat = feature[n] as number;
      }
      sum += value[n] as number;
    }
    out[d] = sum;
  }
  return visited;
}
