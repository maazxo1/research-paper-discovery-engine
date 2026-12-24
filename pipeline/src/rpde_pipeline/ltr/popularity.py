"""Popularity-stratified evaluation and training weights for the learned ranker (ADR-034).

CitCtx labels come from citations, so the cited (relevant) paper of a query is far more
popular than a typical paper of the corpus: a ranker can score well on CitCtx by ranking
popular papers first, and that does not carry over to searches for less cited papers. On
the sample, 83% of CitCtx positives are in the citation-selected OpenAlex part (median 145
citations), while LitSearch targets the rest (median 11), and a ranker trained without a
correction lost half its nDCG@10 there.

The correction follows popularity-stratified evaluation (Steck, "Item popularity and
recommendation accuracy", RecSys 2011): bucket each query by the corpus citation
percentile of its relevant paper, with buckets of equal corpus mass, and

* evaluate with the mean of per-bucket means (each popularity level counts the same, as it
  does in the corpus), and
* train with per-query weights that make the weighted bucket distribution uniform, which is
  the inverse-propensity form of the same correction.

Everything here is computed from training data and the corpus only; LitSearch is not used.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: Popularity buckets of equal corpus mass (quintiles of the citation percentile).
BUCKETS = 5
#: Upper bound on a query weight (after normalising to mean 1): keeps a handful of queries
#: about rare unpopular targets from dominating the gradient.
MAX_WEIGHT = 10.0
NO_BUCKET = -1
#: A stratum needs this many evaluation queries for its mean to be worth averaging in
#: (nDCG@10 per query has a standard deviation near 0.4, so 30 queries give a standard
#: error near 0.07). Smaller low-popularity buckets are merged upward (`merge_small`).
MIN_STRATUM = 30


def corpus_percentiles(cited_by: np.ndarray) -> np.ndarray:
    """Mid-rank percentile of each document's citation count within the corpus, in [0, 1).

    Ties share their average rank, so the 19% of papers with no citations all get the same
    percentile instead of being split arbitrarily across buckets."""
    c = np.asarray(cited_by, dtype=np.float64)
    n = c.size
    if n == 0:
        return np.zeros(0)
    order = np.argsort(c, kind="stable")
    sorted_c = c[order]
    # first index of each value's run and the run lengths
    starts = np.flatnonzero(np.concatenate([[True], sorted_c[1:] != sorted_c[:-1]]))
    lengths = np.diff(np.concatenate([starts, [n]]))
    mid = starts + (lengths - 1) / 2.0
    ranks = np.empty(n)
    ranks[order] = np.repeat(mid, lengths)
    return ranks / n


def bucket_of(percentile: np.ndarray, buckets: int = BUCKETS) -> np.ndarray:
    b = (np.asarray(percentile, dtype=np.float64) * buckets).astype(np.int64)
    return np.asarray(np.minimum(b, buckets - 1), dtype=np.int64)


def query_buckets(
    relevant: Sequence[Sequence[int]], doc_percentile: np.ndarray, buckets: int = BUCKETS
) -> np.ndarray:
    """Bucket of each query from the mean corpus percentile of its grade-3 documents;
    NO_BUCKET for a query without one."""
    out = np.full(len(relevant), NO_BUCKET, dtype=np.int64)
    for i, docs in enumerate(relevant):
        if len(docs):
            p = float(np.mean(doc_percentile[np.asarray(docs, dtype=np.int64)]))
            out[i] = int(bucket_of(np.asarray([p]), buckets)[0])
    return out


def merge_small(
    qbuckets: np.ndarray, min_queries: int = MIN_STRATUM, buckets: int = BUCKETS
) -> np.ndarray:
    """Bucket → stratum map (index = bucket) that merges buckets with fewer than
    `min_queries` queries into the next more popular one, from the least popular up; a
    small remainder at the top joins the last stratum. Apply it with `apply_strata`."""
    qb = np.asarray(qbuckets)
    counts = np.bincount(qb[qb != NO_BUCKET], minlength=buckets)
    strata = np.zeros(buckets, dtype=np.int64)
    current, filled = 0, 0
    for b in range(buckets):
        strata[b] = current
        filled += int(counts[b])
        if filled >= min_queries and b < buckets - 1:
            current, filled = current + 1, 0
    if filled < min_queries and current > 0:  # the top remainder is too small on its own
        strata[strata == current] = current - 1
    return strata


def apply_strata(qbuckets: np.ndarray, strata: np.ndarray) -> np.ndarray:
    qb = np.asarray(qbuckets)
    return np.where(qb == NO_BUCKET, NO_BUCKET, strata[np.maximum(qb, 0)])


def balancing_weights(
    qbuckets: np.ndarray, buckets: int = BUCKETS, max_weight: float = MAX_WEIGHT
) -> np.ndarray:
    """Per-query weights under which every bucket carries the same total weight.

    Weight ∝ 1 / (share of queries in the bucket), normalised to mean 1 over bucketed
    queries with no weight above `max_weight`. Unbucketed queries get 1."""
    qb = np.asarray(qbuckets)
    w = np.ones(qb.size)
    has = qb != NO_BUCKET
    if not has.any():
        return w
    counts = np.bincount(qb[has], minlength=buckets).astype(np.float64)
    present = counts > 0
    target = np.where(present, 1.0 / present.sum(), 0.0)
    share = counts / counts.sum()
    raw = np.divide(target, share, out=np.zeros(buckets), where=present)
    wb = raw[qb[has]]
    # Clip and renormalise until both hold: mean 1 and no weight above the cap (one pass
    # is not enough, since renormalising after a clip raises every weight again).
    if max_weight <= 1.0:
        raise ValueError("max_weight must exceed 1 (the mean weight)")
    for _ in range(100):
        wb = wb / wb.mean()
        if wb.max() <= max_weight * (1 + 1e-12):
            break
        wb = np.minimum(wb, max_weight)
    w[has] = wb
    return w


def stratified_mean(values: np.ndarray, qbuckets: np.ndarray, buckets: int = BUCKETS) -> float:
    """Mean of the per-bucket means over the non-empty buckets (unbucketed queries ignored)."""
    v, qb = np.asarray(values, dtype=np.float64), np.asarray(qbuckets)
    means = [float(v[qb == b].mean()) for b in range(buckets) if np.any(qb == b)]
    return float(np.mean(means)) if means else 0.0


def by_bucket(
    values: np.ndarray, qbuckets: np.ndarray, buckets: int = BUCKETS
) -> list[dict[str, float]]:
    v, qb = np.asarray(values, dtype=np.float64), np.asarray(qbuckets)
    return [
        {"bucket": b, "queries": int(np.sum(qb == b)), "mean": float(v[qb == b].mean())}
        for b in range(buckets)
        if np.any(qb == b)
    ]


def row_weights(query_weights: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Repeats each query's weight over its rows. Constant within a query, it acts as a
    query weight in LightGBM's lambdarank gradients and in its NDCG metric."""
    return np.repeat(np.asarray(query_weights, dtype=np.float64), np.asarray(sizes))
