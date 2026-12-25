/**
 * The rerank blend (doc 06 §6): final = α·z(ce) + (1 − α)·z(ltr), each score list
 * standardised over the reranked items. α is chosen by `rpde … rerank tune`.
 */

/** Best on the judged dev queries, and confirmed on the judged test queries (ADR-039). */
export const DEFAULT_ALPHA = 0.4;

/**
 * Below this standard deviation a list counts as flat. The scores are O(1) logits, so a
 * smaller spread is rounding noise, and standardising it would amplify that noise into a
 * full reorder (it would also not survive a shift of the list).
 */
export const MIN_SPREAD = 1e-9;

/** Standard scores; all zeros when the list's spread is under MIN_SPREAD. */
export function zScores(xs: ArrayLike<number>): Float64Array {
  const n = xs.length;
  const out = new Float64Array(n);
  if (n === 0) return out;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += xs[i] as number;
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) v += ((xs[i] as number) - mean) ** 2;
  const sd = Math.sqrt(v / n);
  if (!(sd >= MIN_SPREAD)) return out;
  for (let i = 0; i < n; i++) out[i] = ((xs[i] as number) - mean) / sd;
  return out;
}

/**
 * Indices of the items in blended order (best first; ties keep the LTR order, i.e. the
 * input order) and the blended scores.
 */
export function blendOrder(
  ce: ArrayLike<number>,
  ltr: ArrayLike<number>,
  alpha = DEFAULT_ALPHA,
): { readonly order: number[]; readonly scores: Float64Array } {
  if (ce.length !== ltr.length) throw new Error("blend: one cross-encoder score per item");
  if (!(alpha >= 0 && alpha <= 1)) throw new RangeError("blend: alpha must be in [0, 1]");
  const zc = zScores(ce);
  const zl = zScores(ltr);
  const scores = new Float64Array(ce.length);
  for (let i = 0; i < ce.length; i++) {
    scores[i] = alpha * (zc[i] as number) + (1 - alpha) * (zl[i] as number);
  }
  const order = Array.from(scores, (_, i) => i).sort(
    (a, b) => (scores[b] as number) - (scores[a] as number) || a - b,
  );
  return { order, scores };
}
