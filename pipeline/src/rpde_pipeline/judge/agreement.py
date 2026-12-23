"""Agreement between judges and with the human audit (doc 08 §2).

Cohen's κ (unweighted and quadratic-weighted, the usual choice for ordinal 0–3 grades) and
the confusion matrix. Reported for judge vs judge and for each judge vs the 300 human
labels, so the report can say how far the LLM judgements can be trusted.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

GRADES = 4


def confusion(a: Sequence[int], b: Sequence[int], k: int = GRADES) -> NDArray[np.int64]:
    if len(a) != len(b):
        raise ValueError("confusion: label lists differ in length")
    m = np.zeros((k, k), dtype=np.int64)
    for x, y in zip(a, b, strict=True):
        if not (0 <= x < k and 0 <= y < k):
            raise ValueError(f"confusion: grade outside 0..{k - 1}: {x}, {y}")
        m[x, y] += 1
    return m


def cohen_kappa(
    a: Sequence[int],
    b: Sequence[int],
    weights: Literal["none", "quadratic"] = "none",
    k: int = GRADES,
) -> float:
    """κ = 1 − Σ w·O / Σ w·E, with O the observed and E the chance-expected joint shares."""
    m = confusion(a, b, k).astype(np.float64)
    n = m.sum()
    if n == 0:
        raise ValueError("cohen_kappa: no labels")
    o = m / n
    e = np.outer(o.sum(axis=1), o.sum(axis=0))
    i, j = np.indices((k, k))
    w = (i != j).astype(np.float64) if weights == "none" else ((i - j) / (k - 1)) ** 2
    denom = float((w * e).sum())
    if denom == 0:
        # Both raters used one and the same grade throughout: agreement is total but κ is
        # undefined; report 1 only when they agree everywhere.
        return 1.0 if float((w * o).sum()) == 0 else 0.0
    return 1.0 - float((w * o).sum()) / denom
