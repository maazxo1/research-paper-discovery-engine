"""Ranking metrics and paired significance tests (doc 08 §3).

All metrics use binary relevance (LitSearch gold papers). Per-query arrays are kept so that
systems can be compared query by query:

* Recall@k = |gold ∩ top k| / |gold|, LitSearch's headline metric (Ajith et al., 2024).
* nDCG@k with binary gains, ideal DCG over min(|gold|, k) relevant documents.
* Paired randomisation (sign-flip) test on the per-query differences of the mean, the
  test Smucker et al. (CIKM 2007) recommend for IR system comparisons.
* Percentile bootstrap 95% confidence intervals over queries.
* Holm–Bonferroni correction across a family of comparisons.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Run = Mapping[int, Sequence[int]]
"""qid → ranked doc ids, best first."""
Qrels = Mapping[int, Sequence[int]]
"""qid → gold doc ids."""

F64 = NDArray[np.float64]


def recall_at(run: Run, qrels: Qrels, qids: Sequence[int], k: int) -> F64:
    out = np.zeros(len(qids))
    for i, q in enumerate(qids):
        gold = set(qrels[q])
        if gold:
            out[i] = len(gold.intersection(run.get(q, ())[:k])) / len(gold)
    return out


def ndcg_at(run: Run, qrels: Qrels, qids: Sequence[int], k: int) -> F64:
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    out = np.zeros(len(qids))
    for i, q in enumerate(qids):
        gold = set(qrels[q])
        if not gold:
            continue
        ranked = run.get(q, ())[:k]
        dcg = sum(discounts[r] for r, d in enumerate(ranked) if d in gold)
        idcg = discounts[: min(len(gold), k)].sum()
        out[i] = dcg / idcg
    return out


def randomization_test(a: F64, b: F64, n: int = 10_000, seed: int = 0) -> float:
    """Two-sided p-value for mean(b - a) == 0 by random sign flips of paired differences."""
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same shape")
    d = b - a
    observed = abs(d.mean())
    if observed == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, n, 1000):  # chunks bound memory at 1000 x |queries|
        m = min(1000, n - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(m, d.size))
        hits += int((np.abs((signs * d).mean(axis=1)) >= observed - 1e-12).sum())
    return (hits + 1) / (n + 1)


def bootstrap_ci(x: F64, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n, x.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values (monotone, capped at 1), in input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


@dataclass(frozen=True)
class Comparison:
    base: str
    system: str
    metric: str
    delta: float
    p: float
    p_holm: float
