"""IVF index construction (doc 04 §8, ADR-027).

Layout: spherical k-means on the full 1024-d vectors; int8 centroids in the full space (hot
set); per cluster, only the 1024-bit sign codes. A query is probed against the centroids with
its float vector and the candidates are rescored asymmetrically (float query · ±1 code). The
measurements behind this layout are in doc 04 §8.1.

All encodings match `@rpde/codecs` bit for bit, verified by tests/test_vectors.py against
values the TypeScript functions produce:
- sign codes: bit i of the 1024-d vector set when v[i] > 0, LSB-first (= `binarize`, read as
  little-endian 32-bit words by `ClusterReader`);
- int8: scale = max|v| / 127 (1 for a zero vector), q = round-half-up(v / scale)
  (= `quantizeI8`, which uses JS `Math.round`);
- f16: numpy's float16 cast (round to nearest even, = `f32ToF16`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

log = logging.getLogger(__name__)

F32 = npt.NDArray[np.float32]
I8 = npt.NDArray[np.int8]
I64 = npt.NDArray[np.int64]

DOCS_PER_CLUSTER = 488  # 488 x 128 B of codes ~ 62 KB per cluster file (doc 04 §2)
BALANCE_FACTOR = 2.0  # split clusters larger than 2 x the mean size (doc 04 §8)
NPROBE = 8  # the minimum the Worker probes; it probes up to NPROBE_MAX when packs leave room
NPROBE_MAX = 12
TOP = 100
MIN_ANN_10_AT_100 = 0.80  # build gate (doc 04 §8)


def sign_codes(x: F32) -> npt.NDArray[np.uint8]:
    """N x D floats → N x D/8 bytes, bit i = (x[i] > 0), LSB-first (= codecs `binarize`)."""
    return np.packbits(x > 0, axis=1, bitorder="little")


def quantize_i8(x: F32) -> tuple[I8, F32]:
    """Row-wise symmetric int8 (= codecs `quantizeI8`): returns (q, scale)."""
    max_abs = np.abs(x).max(axis=1)
    scale = np.where(max_abs == 0, 1.0, max_abs / 127.0).astype(np.float64)
    q = np.floor(x.astype(np.float64) / scale[:, None] + 0.5)  # JS Math.round: half up
    return np.clip(q, -127, 127).astype(np.int8), scale.astype(np.float32)


def l2n(x: F32) -> F32:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def _kmeans(p: F32, k: int, seed: int) -> tuple[F32, I64]:
    import faiss

    km = faiss.Kmeans(p.shape[1], k, niter=25, spherical=True, seed=seed, verbose=False)
    km.train(p)
    _, assign = km.index.search(p, 1)
    if km.centroids is None:
        raise RuntimeError("faiss k-means produced no centroids")
    return km.centroids.astype(np.float32), assign[:, 0].astype(np.int64)


def balanced_kmeans(p: F32, k: int, seed: int = 1234) -> I64:
    """Spherical k-means, then split every cluster over BALANCE_FACTOR x the mean size."""
    _, assign = _kmeans(p, k, seed)
    limit = BALANCE_FACTOR * len(p) / k
    next_id = int(assign.max()) + 1
    changed = True
    while changed:
        changed = False
        sizes = np.bincount(assign)
        for c in np.flatnonzero(sizes > limit):
            members = np.flatnonzero(assign == c)
            parts = int(np.ceil(len(members) / (len(p) / k)))
            _, sub = _kmeans(p[members], parts, seed + int(c))
            for s in range(1, parts):
                assign[members[sub == s]] = next_id
                next_id += 1
            changed = True
    # Drop empty ids: renumber 0..K'-1.
    _, assign = np.unique(assign, return_inverse=True)
    sizes = np.bincount(assign)
    log.info(
        "k-means: K=%d (asked %d), sizes min %d / median %d / max %d",
        len(sizes),
        k,
        sizes.min(),
        int(np.median(sizes)),
        sizes.max(),
    )
    return assign.astype(np.int64)


@dataclass
class Ivf:
    """The index in doc-id order (cluster-major)."""

    order: I64  # doc id → corpus row
    first_doc: npt.NDArray[np.uint32]  # K + 1
    centroids_q: I8  # K x D (full dimension)
    centroids_scale: F32  # K (f16-rounded, as served)
    codes: npt.NDArray[np.uint8]  # N x D/8 (doc-id order)


def build_ivf(
    x: F32,
    years: npt.NDArray[np.int64],
    seed: int = 1234,
    docs_per_cluster: int = DOCS_PER_CLUSTER,
) -> Ivf:
    """Cluster in the full space, order docs cluster-major (year descending inside a cluster),
    encode."""
    x = l2n(x)
    k = max(1, round(len(x) / docs_per_cluster))
    assign = balanced_kmeans(x, k, seed)
    n_k = int(assign.max()) + 1
    cents = l2n(np.stack([x[assign == c].mean(axis=0) for c in range(n_k)]).astype(np.float32))
    # Neighbouring clusters get neighbouring ids: order clusters along the first principal
    # direction of the centroids, so similar papers share card/doc/graph blocks.
    centred = cents - cents.mean(axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    cluster_order = np.argsort(centred @ axis, kind="stable")
    rank = np.empty(n_k, dtype=np.int64)
    rank[cluster_order] = np.arange(n_k)
    new_assign = rank[assign]
    cents = cents[cluster_order]
    # Doc order: cluster, then year descending, then corpus row (stable, deterministic).
    order = np.lexsort((np.arange(len(x)), -years, new_assign)).astype(np.int64)
    sizes = np.bincount(new_assign, minlength=n_k)
    first_doc = np.concatenate([[0], np.cumsum(sizes)]).astype(np.uint32)
    cq, cs = quantize_i8(cents)
    return Ivf(
        order=order,
        first_doc=first_doc,
        centroids_q=cq,
        centroids_scale=cs.astype(np.float16).astype(np.float32),
        codes=sign_codes(x[order]),
    )


def probe_order(ivf: Ivf, q: F32) -> tuple[I64, npt.NDArray[np.float64]]:
    """Clusters by descending centroid score (int8 centroid · float query x scale), and the
    scores. Ties keep the lower cluster id (stable sort), as the Worker does."""
    cent = (ivf.centroids_q.astype(np.float64) @ q.astype(np.float64)) * ivf.centroids_scale
    return np.argsort(-cent, kind="stable").astype(np.int64), cent


def code_scores(codes: npt.NDArray[np.uint8], q: F32) -> npt.NDArray[np.float64]:
    """Asymmetric score of each code: the sum of q[i] over its set bits (float64)."""
    bits = np.unpackbits(codes, axis=1, bitorder="little").astype(np.float64)
    return bits @ q.astype(np.float64)


def ivf_search(ivf: Ivf, q: F32, nprobe: int = NPROBE, top: int = TOP) -> I64:
    """The Worker's query path (doc 04 §8), returning doc ids: float query · int8 centroids →
    top `nprobe` clusters → asymmetric score Σ q_i over the set code bits of every candidate
    (rank-equivalent to q · sign(x)) → top `top`."""
    probes = probe_order(ivf, q)[0][:nprobe]
    cand = np.concatenate(
        [np.arange(ivf.first_doc[c], ivf.first_doc[c + 1]) for c in probes]
    ).astype(np.int64)
    if len(cand) == 0:
        return cand
    score = code_scores(ivf.codes[cand], q)
    # Ties: lower doc id first (the Worker's order).
    return cand[np.lexsort((cand, -score))[:top]]


@dataclass(frozen=True)
class AnnQuality:
    """Neighbour recall of `ivf_search` against exact cosine (held-out paper queries)."""

    at_10_in_100: float  # share of the exact top 10 found in the ANN top 100 (the gate)
    at_100_in_100: float  # share of the exact top 100 found in the ANN top 100 (reported)
    nprobe: int
    n_queries: int


def ann_quality(
    ivf: Ivf, x: F32, nprobe: int = NPROBE, n_queries: int = 1000, seed: int = 7
) -> AnnQuality:
    """Build gate (doc 04 §8). Each query is a held-out paper's vector; the paper itself is
    excluded from both lists. 10@100 is the standard measure for a candidate generator whose
    output a ranker reorders; exact top-100 overlap is reported but not gated, because no
    compact code preserves the order of near-ties at rank 100 (doc 04 §8.1)."""
    x = l2n(x)
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(x), size=min(n_queries, len(x)), replace=False)
    doc_of_row = np.empty(len(x), dtype=np.int64)
    doc_of_row[ivf.order] = np.arange(len(x))
    hit10 = hit100 = 0
    for r in rows:
        exact = np.argsort(-(x @ x[r]), kind="stable")
        exact_docs = doc_of_row[exact[exact != r][:TOP]]
        got = [d for d in ivf_search(ivf, x[r], nprobe, TOP + 1).tolist() if d != doc_of_row[r]]
        got_set = set(got[:TOP])
        hit10 += sum(1 for d in exact_docs[:10].tolist() if d in got_set)
        hit100 += sum(1 for d in exact_docs.tolist() if d in got_set)
    n = len(rows)
    return AnnQuality(hit10 / (10 * n), hit100 / (TOP * n), nprobe, n)
