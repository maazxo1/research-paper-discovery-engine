"""Similar papers for a weekly merge, without a GPU (ADR-041).

A full build compares every paper with every other one. An update only compares the week's new
papers with the corpus, in one pass over the vectors, and changes two things:

- **new papers** get their own list, from the same candidates and blend as a full build;
- **existing papers** take a new paper into their list when it beats their current last entry.
  The pass checks every (new, existing) pair by text similarity, so no such pair is missed;
  citation signals come from the new paper's own candidates.

What it leaves for the next full build: links between two existing papers do not change, even
if a new paper cites both, and the blend weights and byte scale stay as fitted.
"""

from __future__ import annotations

import logging

import numpy as np

from rpde_pipeline.similar import (
    F32,
    I32,
    I64,
    K_EACH,
    K_OUT,
    Pairs,
    SimilarPairs,
    _top_pairs,
    candidate_pairs,
    citation_profiles,
    emb_scorer,
    sparse_topk,
)
from rpde_pipeline.vectors import Matrix, unit_rows

log = logging.getLogger(__name__)

SCAN_ROWS = 8_192  # corpus rows per product: 180 MB of scores against 5,500 new papers


def _entry_scores(sim: SimilarPairs, n_old: int, k: int) -> F32:
    """The blended score a pair must beat to enter each existing paper's list."""
    size = np.bincount(sim.i, minlength=n_old)
    worst = np.full(n_old, np.inf, np.float32)
    np.minimum.at(worst, sim.i, sim.raw)
    worst[size < k] = -np.inf
    return worst


def _scan(
    x: Matrix, n_old: int, entry: F32, w_emb: float, bias: float, k: int
) -> tuple[tuple[I32, I32, F32], tuple[I32, I32, F32]]:
    """One pass over the corpus: (each new paper's k nearest others, every (existing, new)
    pair whose text similarity alone beats the existing paper's entry score)."""
    n = len(x)
    n_new = n - n_old
    q = unit_rows(x, slice(n_old, n))
    k = min(k, n - 1)
    best_s = np.full((n_new, k), -np.inf, np.float32)
    best_j = np.zeros((n_new, k), np.int64)
    back: list[tuple[I32, I32, F32]] = []
    for lo in range(0, n, SCAN_ROWS):
        hi = min(lo + SCAN_ROWS, n)
        s = q @ unit_rows(x, slice(lo, hi)).T
        old_hi = min(hi, n_old)
        if lo < old_hi:
            r, c = np.nonzero(w_emb * s[:, : old_hi - lo] + bias > entry[lo:old_hi])
            back.append(((c + lo).astype(np.int32), (r + n_old).astype(np.int32), s[r, c]))
        if hi > n_old:  # never your own neighbour
            own = np.arange(max(lo, n_old), hi)
            s[own - n_old, own - lo] = -np.inf
        m = min(k, hi - lo)
        top = np.argpartition(-s, m - 1, axis=1)[:, :m]
        cat_s = np.concatenate([best_s, np.take_along_axis(s, top, axis=1)], axis=1)
        cat_j = np.concatenate([best_j, top + lo], axis=1)
        keep = np.argpartition(-cat_s, k - 1, axis=1)[:, :k]
        best_s = np.take_along_axis(cat_s, keep, axis=1)
        best_j = np.take_along_axis(cat_j, keep, axis=1)
    rows = np.repeat(np.arange(n_old, n, dtype=np.int32), k)
    near = (rows, best_j.ravel().astype(np.int32), best_s.ravel())
    empty = (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32))
    if not back:
        return near, empty
    i, j, sim = (np.concatenate(col) for col in zip(*back, strict=True))
    return near, (i, j, sim)


def _without(pairs: Pairs, other: Pairs, n: int) -> Pairs:
    """`pairs` that are not in `other`."""
    key = pairs.i.astype(np.int64) * n + pairs.j
    keep = ~np.isin(key, other.i.astype(np.int64) * n + other.j)
    return Pairs(pairs.i[keep], pairs.j[keep], pairs.x[keep])


def update_similar(
    sim: SimilarPairs, src: I64, dst: I64, vectors: Matrix, n_old: int, k: int = K_OUT
) -> SimilarPairs:
    """`sim` covers rows 0..n_old, which must be the same papers as when it was built; rows
    n_old.. of `vectors` are new. `src`/`dst` are the citations of the whole corpus, new papers
    included."""
    n = len(vectors)
    if (sim.n and sim.n != n_old) or (len(sim.i) and int(max(sim.i.max(), sim.j.max())) >= n_old):
        raise ValueError(f"similar papers were built for a corpus of {sim.n}, not {n_old}")
    if n == n_old:
        return sim
    blend, scale = sim.blend, sim.scale
    near, back = _scan(vectors, n_old, _entry_scores(sim, n_old, k), blend.w[2], blend.b, K_EACH)

    new_rows = np.arange(n_old, n)
    cocite, coupling = citation_profiles(n, src, dst)
    own = candidate_pairs(
        n,
        {
            "cocite": sparse_topk(cocite, rows=new_rows),
            "coupling": sparse_topk(coupling, rows=new_rows),
            "emb": near,
        },
        emb_scorer(vectors),
    )
    # The same pairs seen from the existing paper, plus those only text similarity found.
    old = own.j < n_old
    turned = Pairs(own.j[old], own.i[old], own.x[old])
    text_only = np.zeros((len(back[0]), 3), np.float32)
    text_only[:, 2] = back[2]
    extra = _without(Pairs(back[0], back[1], text_only), turned, n)

    added = Pairs(
        np.concatenate([own.i, turned.i, extra.i]),
        np.concatenate([own.j, turned.j, extra.j]),
        np.concatenate([own.x, turned.x, extra.x]),
    )
    added, raw = _top_pairs(added, blend.score(added.x), k)
    score, comp = scale.apply(added, raw)

    i = np.concatenate([sim.i, added.i])
    all_raw = np.concatenate([sim.raw, raw.astype(np.float32)])
    order = np.lexsort((-all_raw, i))
    starts = np.searchsorted(i[order], i[order], side="left")
    sel = order[np.arange(len(order)) - starts < k]
    changed = np.unique(added.i[added.i < n_old])
    log.info("similar papers: %d new, %d existing papers offered one", n - n_old, len(changed))
    return SimilarPairs(
        i[sel],
        np.concatenate([sim.j, added.j])[sel],
        np.concatenate([sim.score, score])[sel],
        np.concatenate([sim.components, comp])[sel],
        all_raw[sel],
        blend,
        scale,
        sim.report,
        n,
    )
