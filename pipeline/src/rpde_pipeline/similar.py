"""Similar papers (doc 05 §6, plan step 3.4): the SIM section of the graph blocks.

Three signals, each scored as a cosine between weighted sparse or dense vectors:

- **bibliographic coupling**: two papers cite the same works. Row i = the works paper i
  cites, each weighted by idf = log(N / (1 + in-degree)), so citing a classic everybody
  cites says little and a rare shared reference says a lot.
- **co-citation**: two papers are cited by the same works. Row i = the papers citing i,
  weighted by log(N / (1 + out-degree)), so a survey citing 300 papers links them weakly.
- **embedding similarity**: cosine of the Qwen3 vectors (exact top-k, GPU when available).

Boyack & Klavans (JASIST 2010) found coupling slightly more accurate than co-citation, both
far ahead of direct citation, and a text + citation hybrid best of all. The blend weights
here are not guessed: `fit_blend` learns them by logistic regression on **held-out
citations** (hide some citation edges, then ask which candidate pairs they were), and
reports MAP and nDCG@20 per signal on a disjoint test split.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.optimize import minimize

from rpde_pipeline.durable import replace_durably

log = logging.getLogger(__name__)

I32 = npt.NDArray[np.int32]
I64 = npt.NDArray[np.int64]
F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
U8 = npt.NDArray[np.uint8]

K_EACH = 30  # candidates per signal and paper
K_OUT = 20  # similar papers stored per paper (doc 04 §9)
PRODUCT_BUDGET = 20_000_000  # multiplications per sparse product (bounds its result)
SCORE_CHUNK = 65_536  # pairs scored at a time (two float32 blocks of 256 MB at 1024-d)
PAPER_BLOCK = 32_768  # papers whose candidate pairs are in memory at a time
GPU_SCORES = 2**28  # similarity scores per GPU product (1 GB as float32)
SIGNALS = ("cocite", "coupling", "emb")


@dataclass(frozen=True)
class Pairs:
    """Candidate pairs (i, j), i != j, with one score column per signal (0 = not found)."""

    i: I32
    j: I32
    x: F32  # shape (len, 3) in SIGNALS order

    def __len__(self) -> int:
        return len(self.i)


def _normalise_rows(m: sp.csr_matrix) -> sp.csr_matrix:
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    return sp.csr_matrix(sp.diags(inv) @ m)


def citation_profiles(n: int, src: I64, dst: I64) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """(coupling rows, co-citation rows), IDF-weighted and L2-normalised."""
    a = sp.csr_matrix((np.ones(len(src), np.float32), (src, dst)), shape=(n, n))
    a.sum_duplicates()
    a.data[:] = 1.0
    indeg = np.bincount(dst, minlength=n)
    outdeg = np.bincount(src, minlength=n)
    idf_in = np.log(n / (1.0 + indeg)).astype(np.float32)
    idf_out = np.log(n / (1.0 + outdeg)).astype(np.float32)
    coupling = _normalise_rows(sp.csr_matrix(a @ sp.diags(idf_in)))
    cocite = _normalise_rows(sp.csr_matrix(a.T.tocsr() @ sp.diags(idf_out)))
    return cocite.astype(np.float32), coupling.astype(np.float32)


def _row_chunks(x: sp.csr_matrix, rows: I64, budget: int) -> list[I64]:
    """Splits `rows` so that each chunk's product with xT stays near `budget` multiplications
    (at least one row each). The cost of a row is the summed length of the columns it uses:
    a paper that cites a classic is compared with everyone else citing it."""
    if len(rows) == 0:
        return []
    column_len = np.bincount(x.indices, minlength=x.shape[1])
    running = np.r_[0, np.cumsum(column_len[x.indices], dtype=np.int64)]
    cost = running[x.indptr[rows + 1]] - running[x.indptr[rows]]
    chunk_of = (np.cumsum(cost) - cost) // budget
    return np.split(rows, np.flatnonzero(np.diff(chunk_of)) + 1)


def sparse_topk(
    x: sp.csr_matrix, k: int = K_EACH, rows: I64 | None = None, budget: int = PRODUCT_BUDGET
) -> tuple[I32, I32, F32]:
    """Top-k cosine neighbours (excluding self) of the given rows (default: all) of a
    row-normalised matrix."""
    xt = x.T.tocsr()
    ii: list[I32] = []
    jj: list[I32] = []
    ss: list[F32] = []
    todo = np.arange(x.shape[0]) if rows is None else rows
    for chunk in _row_chunks(x, todo, budget):
        s = sp.csr_matrix(x[chunk] @ xt)
        for r, row in enumerate(chunk.tolist()):
            lo, hi = s.indptr[r], s.indptr[r + 1]
            cols, vals = s.indices[lo:hi], s.data[lo:hi]
            keep = cols != row
            cols, vals = cols[keep], vals[keep]
            if len(cols) == 0:
                continue
            if len(cols) > k:
                top = np.argpartition(-vals, k - 1)[:k]
                cols, vals = cols[top], vals[top]
            ii.append(np.full(len(cols), row, np.int32))
            jj.append(cols.astype(np.int32))
            ss.append(vals.astype(np.float32))
    if not ii:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(ss)


def dense_topk(
    v: F32, k: int = K_EACH, chunk: int = 512, use_gpu: bool = True
) -> tuple[I32, I32, F32]:
    """Exact top-k inner-product neighbours of L2-normalised rows. Uses CUDA through torch
    when available (1M x 1024 in minutes on an 8 GB GPU), else numpy (fine at 100k)."""
    n = v.shape[0]
    k = min(k, n - 1)
    chunk = max(1, min(chunk, GPU_SCORES // n))
    out_j = np.empty((n, k), np.int32)
    out_s = np.empty((n, k), np.float32)
    try:
        import torch

        use_cuda = use_gpu and bool(torch.cuda.is_available())
    except ImportError:
        use_cuda = False
    if use_cuda:
        import torch

        base = torch.empty(v.shape, dtype=torch.float16, device="cuda")
        for start in range(0, n, SCORE_CHUNK):  # copied in blocks: v may be a memory map
            part = np.array(v[start : start + SCORE_CHUNK], dtype=np.float16)
            base[start : start + SCORE_CHUNK] = torch.from_numpy(part)
        for start in range(0, n, chunk):
            q = base[start : start + chunk]
            s = (q @ base.T).float()
            rows = torch.arange(s.shape[0], device=s.device)
            s[rows, rows + start] = -math.inf  # never your own neighbour
            vals, idx = torch.topk(s, k, dim=1)
            out_j[start : start + chunk] = idx.cpu().numpy().astype(np.int32)
            out_s[start : start + chunk] = vals.cpu().numpy()
        del base
        torch.cuda.empty_cache()
    else:
        base32 = np.asarray(v, dtype=np.float32)
        for start in range(0, n, chunk):
            sc = base32[start : start + chunk] @ base32.T
            sc[np.arange(sc.shape[0]), np.arange(sc.shape[0]) + start] = -np.inf
            ix = np.argpartition(-sc, k - 1, axis=1)[:, :k]
            out_j[start : start + chunk] = ix
            out_s[start : start + chunk] = np.take_along_axis(sc, ix, axis=1)
    return np.repeat(np.arange(n, dtype=np.int32), k), out_j.ravel(), out_s.ravel()


def candidate_pairs(
    n: int,
    lists: dict[str, tuple[I32, I32, F32]],
    emb_score: Callable[[I32, I32], F32],
) -> Pairs:
    """Union of every signal's top-k; each pair gets each signal's score (0 if absent), and
    the exact embedding cosine for every pair."""
    keys: list[I64] = []
    for name in SIGNALS:
        i, j, _ = lists[name]
        keys.append(i.astype(np.int64) * n + j)
    allk = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    x = np.zeros((len(allk), 3), np.float32)
    for col, name in enumerate(SIGNALS):
        i, j, s = lists[name]
        k = i.astype(np.int64) * n + j
        order = np.argsort(k)
        k, s = k[order], s[order]
        pos = np.searchsorted(allk, k)
        x[pos, col] = s
    pi = (allk // n).astype(np.int32)
    pj = (allk % n).astype(np.int32)
    x[:, 2] = emb_score(pi, pj)
    return Pairs(pi, pj, x)


def emb_scorer(v: F32, chunk: int = SCORE_CHUNK) -> Callable[[I32, I32], F32]:
    def score(i: I32, j: I32) -> F32:
        out = np.empty(len(i), np.float32)
        for s in range(0, len(i), chunk):
            a = np.asarray(v[i[s : s + chunk]], np.float32)
            b = np.asarray(v[j[s : s + chunk]], np.float32)
            out[s : s + chunk] = np.einsum("ij,ij->i", a, b)
        return out

    return score


# ---- blend weights from held-out citations -------------------------------------------------


@dataclass(frozen=True)
class Blend:
    """score = w · [cocite, coupling, emb] + b (a logit; only the order matters)."""

    w: tuple[float, float, float]
    b: float

    def score(self, x: F32) -> F64:
        return np.asarray(np.asarray(x, np.float64) @ np.asarray(self.w) + self.b, np.float64)


def fit_logistic(x: F32, y: npt.NDArray[np.bool_], l2: float = 1e-3) -> Blend:
    """L2-regularised logistic regression (L-BFGS); class-balanced weights."""
    xx = np.asarray(x, np.float64)
    yy = y.astype(np.float64)
    pos = max(1.0, yy.sum())
    neg = max(1.0, len(yy) - yy.sum())
    sw = np.where(yy > 0, 0.5 / pos, 0.5 / neg)

    def loss(theta: F64) -> tuple[float, F64]:
        w, b = theta[:-1], theta[-1]
        z = xx @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        ll = -(sw * (yy * np.logaddexp(0, -z) + (1 - yy) * np.logaddexp(0, z))).sum()
        reg = 0.5 * l2 * float(w @ w)
        g = sw * (p - yy)
        grad = np.r_[xx.T @ g + l2 * w, g.sum()]
        return float(-ll + reg), grad

    res = minimize(loss, np.zeros(xx.shape[1] + 1), jac=True, method="L-BFGS-B")
    w = res.x[:-1]
    return Blend((float(w[0]), float(w[1]), float(w[2])), float(res.x[-1]))


def ranking_metrics(
    pairs: Pairs, scores: F64, relevant: set[tuple[int, int]], k: int = 20
) -> dict[str, float]:
    """MAP and nDCG@k over the citing papers that have at least one held-out citation."""
    order = np.lexsort((-scores, pairs.i))
    i, j = pairs.i[order], pairs.j[order]
    starts = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
    ends = np.r_[starts[1:], len(i)]
    want: dict[int, int] = {}
    for a, _b in relevant:
        want[a] = want.get(a, 0) + 1
    aps: list[float] = []
    ndcgs: list[float] = []
    seen: set[int] = set()
    for s, e in zip(starts, ends, strict=True):
        q = int(i[s])
        if q not in want:
            continue
        seen.add(q)
        hits = [(q, int(d)) in relevant for d in j[s:e]]
        n_rel = want[q]
        prec_sum, found = 0.0, 0
        for rank, h in enumerate(hits, 1):
            if h:
                found += 1
                prec_sum += found / rank
        aps.append(prec_sum / n_rel)
        dcg = sum(1 / math.log2(r + 1) for r, h in enumerate(hits[:k], 1) if h)
        idcg = sum(1 / math.log2(r + 1) for r in range(1, min(n_rel, k) + 1))
        ndcgs.append(dcg / idcg)
    # Citers whose held-out paper never became a candidate score 0 (a miss, not skipped).
    misses = len(want) - len(seen)
    aps.extend([0.0] * misses)
    ndcgs.extend([0.0] * misses)
    return {
        "queries": float(len(aps)),
        "map": float(np.mean(aps)) if aps else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def holdout_edges(
    src: I64, dst: I64, n_each: int, seed: int = 13
) -> tuple[npt.NDArray[np.bool_], set[tuple[int, int]], set[tuple[int, int]]]:
    """Hide one citation for each of 2·n_each citing papers with ≥ 3 references; split the
    citers in two (fit / test) so no citing paper informs both. Returns (kept-edge mask,
    fit pairs, test pairs)."""
    rng = np.random.default_rng(seed)
    outdeg = np.bincount(src)
    eligible = np.flatnonzero(outdeg >= 3)
    chosen = rng.choice(eligible, size=min(len(eligible), 2 * n_each), replace=False)
    order = np.argsort(src, kind="stable")
    starts = np.searchsorted(src[order], chosen)
    pick = order[starts + rng.integers(0, outdeg[chosen])]
    keep = np.ones(len(src), bool)
    keep[pick] = False
    half = len(chosen) // 2
    fit = {(int(src[e]), int(dst[e])) for e in pick[:half]}
    test = {(int(src[e]), int(dst[e])) for e in pick[half:]}
    return keep, fit, test


# ---- production output ---------------------------------------------------------------------


def bucket2(x: F32, thresholds: tuple[float, float]) -> U8:
    """0 = signal absent, 1..3 = low/medium/high (cut at the given thresholds)."""
    b = np.where(x > 0, 1 + (x >= thresholds[0]) + (x >= thresholds[1]), 0)
    return b.astype(np.uint8)


def _top_pairs(pairs: Pairs, s: F64, k: int) -> tuple[Pairs, F64]:
    """Each paper's k best pairs, papers ascending, best first."""
    order = np.lexsort((-s, pairs.i))
    i = pairs.i[order]
    starts = np.flatnonzero(np.r_[True, i[1:] != i[:-1]]) if len(i) else np.zeros(0, np.int64)
    rank = np.arange(len(i)) - np.repeat(starts, np.diff(np.r_[starts, len(i)]))
    sel = order[rank < k]
    return _subset(pairs, sel), s[sel]


@dataclass(frozen=True)
class Scale:
    """How blended scores and signals become the stored bytes. Fitted over all pairs by a full
    build and reused by weekly updates, so old and new bytes stay comparable."""

    lo: float
    hi: float
    cuts: tuple[tuple[float, float], ...]  # low/medium and medium/high, per signal

    @staticmethod
    def fit(pairs: Pairs, s: F64) -> Scale:
        lo, hi = np.percentile(s, [1, 99.9]) if len(s) else (0.0, 1.0)
        cuts: list[tuple[float, float]] = []
        for col in range(3):
            nz = pairs.x[:, col][pairs.x[:, col] > 0]
            t = np.percentile(nz, [33.3, 66.7]) if len(nz) else (1.0, 1.0)
            cuts.append((float(t[0]), float(t[1])))
        return Scale(float(lo), float(hi), tuple(cuts))

    def apply(self, pairs: Pairs, s: F64) -> tuple[U8, U8]:
        """(score u8, components u8); components = cocite | coupling << 2 | emb << 4 (2-bit
        buckets, doc 04 §9)."""
        span = max(self.hi - self.lo, 1e-9)
        score = np.clip(np.round(255 * (s - self.lo) / span), 0, 255).astype(np.uint8)
        comp = np.zeros(len(s), np.uint8)
        for col, cut in enumerate(self.cuts):
            comp |= bucket2(pairs.x[:, col], cut) << (2 * col)
        return score, comp


def select_similar(blocks: Iterable[Pairs], blend: Blend, k: int = K_OUT) -> SimilarPairs:
    """Top-k pairs per paper by blended score. Blocks hold whole papers in ascending order;
    only the selected pairs are kept."""
    top = [_top_pairs(p, blend.score(p.x), k) for p in blocks]
    kept = Pairs(
        np.concatenate([p.i for p, _ in top]),
        np.concatenate([p.j for p, _ in top]),
        np.concatenate([p.x for p, _ in top]),
    )
    raw = np.concatenate([s for _, s in top])
    scale = Scale.fit(kept, raw)
    score, comp = scale.apply(kept, raw)
    return SimilarPairs(kept.i, kept.j, score, comp, raw.astype(np.float32), blend, scale)


@dataclass(frozen=True)
class SimilarPairs:
    """Stored pairs: papers ascending, best first. `raw` (the blended score), `blend` and
    `scale` are what a weekly update needs to add papers (similar_update.py)."""

    i: I32
    j: I32
    score: U8
    components: U8
    raw: F32
    blend: Blend
    scale: Scale
    report: dict[str, dict[str, float]] = field(default_factory=dict)  # held-out test of the blend
    n: int = 0  # papers in the corpus the pairs were built for

    def save(self, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                i=self.i,
                j=self.j,
                score=self.score,
                components=self.components,
                raw=self.raw,
                blend=np.array([*self.blend.w, self.blend.b]),
                scale=np.array([self.scale.lo, self.scale.hi, *np.ravel(self.scale.cuts)]),
                report=np.array(json.dumps(self.report)),
                n=np.array(self.n),
            )
        replace_durably(tmp, path)

    @staticmethod
    def load(path: Path) -> SimilarPairs:
        with np.load(path) as z:
            w = [float(v) for v in z["blend"]]
            s = [float(v) for v in z["scale"]]
            return SimilarPairs(
                z["i"],
                z["j"],
                z["score"],
                z["components"],
                z["raw"],
                Blend((w[0], w[1], w[2]), w[3]),
                Scale(s[0], s[1], ((s[2], s[3]), (s[4], s[5]), (s[6], s[7]))),
                json.loads(str(z["report"])),
                int(z["n"]),
            )


def _observed(pairs: Pairs, n: int, src: I64, dst: I64) -> npt.NDArray[np.bool_]:
    """Pairs that are a citation still present in the graph (either direction)."""
    if len(src) == 0:
        return np.zeros(len(pairs), bool)
    forward = pairs.i.astype(np.int64) * n + pairs.j
    backward = pairs.j.astype(np.int64) * n + pairs.i
    return np.asarray(np.isin(forward, src * n + dst) | np.isin(backward, src * n + dst))


def _candidates(
    n: int,
    rows: I64,
    cocite: sp.csr_matrix,
    coupling: sp.csr_matrix,
    emb: tuple[I32, I32, F32],
    score_emb: Callable[[I32, I32], F32],
) -> Pairs:
    """Candidate pairs of the given papers (ascending), from all three signals."""
    per_paper = len(emb[0]) // n  # dense_topk returns the same number for every paper
    at = (rows[:, None] * per_paper + np.arange(per_paper)).ravel()
    lists = {
        "cocite": sparse_topk(cocite, rows=rows),
        "coupling": sparse_topk(coupling, rows=rows),
        "emb": (emb[0][at], emb[1][at], emb[2][at]),
    }
    return candidate_pairs(n, lists, score_emb)


def compute_similar(
    n: int, src: I64, dst: I64, vectors: F32, n_holdout: int = 5_000
) -> SimilarPairs:
    """Fit the blend on held-out citations, then build SIM for every paper on the full graph.
    `vectors` may be a float16 memory map."""
    emb = dense_topk(vectors)
    score_emb = emb_scorer(vectors)

    # Only the held-out citers are ranked here, so only their candidates are built.
    keep, fit, test = holdout_edges(src, dst, n_holdout)
    citers = np.unique(np.array([a for a, _ in fit | test], dtype=np.int64))
    held = _candidates(n, citers, *citation_profiles(n, src[keep], dst[keep]), emb, score_emb)
    # Link prediction: an edge the model can still see is not a prediction target.
    held = _subset(held, ~_observed(held, n, src[keep], dst[keep]))
    in_fit = np.isin(held.i, np.array([a for a, _ in fit], dtype=np.int64))
    fit_pairs, test_pairs = _subset(held, in_fit), _subset(held, ~in_fit)
    y = np.array(
        [(int(a), int(b)) in fit for a, b in zip(fit_pairs.i, fit_pairs.j, strict=True)], bool
    )
    blend = fit_logistic(fit_pairs.x, y)
    report = {
        name: ranking_metrics(test_pairs, test_pairs.x[:, col].astype(np.float64), test)
        for col, name in enumerate(SIGNALS)
    }
    report["blend"] = ranking_metrics(test_pairs, blend.score(test_pairs.x), test)
    log.info("similar papers: blend %s, held-out test %s", blend, report)

    cocite, coupling = citation_profiles(n, src, dst)
    blocks = (
        _candidates(n, np.arange(lo, min(lo + PAPER_BLOCK, n)), cocite, coupling, emb, score_emb)
        for lo in range(0, n, PAPER_BLOCK)
    )
    return replace(select_similar(blocks, blend), report=report, n=n)


def _subset(p: Pairs, sel: npt.NDArray[np.bool_] | I64) -> Pairs:
    return Pairs(p.i[sel], p.j[sel], p.x[sel])
