"""IVF index construction (doc 04 §8).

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

PROJ_DIM = 128
DOCS_PER_CLUSTER = 244  # ~62 KB cluster files (doc 04 §2)
BALANCE_FACTOR = 2.0  # split clusters larger than 2 x the mean (doc 04 §8)
NPROBE = 8
HAMMING_KEEP = 400
TOP = 100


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


@dataclass
class Pca:
    mean: F32  # D
    w: F32  # D x PROJ_DIM, row-major (doc 04 §8 projection layout)

    def project(self, x: F32) -> F32:
        """Project and L2-normalise (what the Worker does to a query)."""
        return l2n(((x - self.mean) @ self.w).astype(np.float32))


def fit_pca(x: F32, dim: int = PROJ_DIM, sample: int = 200_000, seed: int = 0) -> Pca:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(sample, len(x)), replace=False)
    xs = x[np.sort(idx)].astype(np.float64)
    mean = xs.mean(axis=0)
    cov = np.cov(xs - mean, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    top = vecs[:, np.argsort(vals)[::-1][:dim]]
    # Deterministic sign: largest-magnitude loading of each component is positive.
    signs = np.sign(top[np.abs(top).argmax(axis=0), np.arange(dim)])
    top = top * np.where(signs == 0, 1, signs)
    kept = vals[np.argsort(vals)[::-1][:dim]].sum() / vals.sum()
    log.info("PCA %d → %d keeps %.1f%% of variance", x.shape[1], dim, 100 * kept)
    # Store what the Worker will use (f16) so the build simulates the served index exactly.
    return Pca(
        mean=mean.astype(np.float16).astype(np.float32),
        w=top.astype(np.float16).astype(np.float32),
    )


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
    centroids_q: I8  # K x D'
    centroids_scale: F32  # K
    codes: npt.NDArray[np.uint8]  # N x 128 (doc-id order)
    v_q: I8  # N x D' (doc-id order)
    v_scale: F32  # N


def build_ivf(x: F32, pca: Pca, years: npt.NDArray[np.int64], seed: int = 1234) -> Ivf:
    """Cluster, order docs cluster-major (year descending inside a cluster), encode."""
    p = pca.project(x)
    k = max(1, round(len(x) / DOCS_PER_CLUSTER))
    assign = balanced_kmeans(p, k, seed)
    n_k = int(assign.max()) + 1
    cents = l2n(np.stack([p[assign == c].mean(axis=0) for c in range(n_k)]).astype(np.float32))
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
    vq, vs = quantize_i8(p[order])
    return Ivf(
        order=order,
        first_doc=first_doc,
        centroids_q=cq,
        centroids_scale=cs.astype(np.float16).astype(np.float32),
        codes=sign_codes(x[order]),
        v_q=vq,
        v_scale=vs.astype(np.float16).astype(np.float32),
    )


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def ivf_search(ivf: Ivf, pca: Pca, q: F32, nprobe: int = NPROBE, top: int = TOP) -> I64:
    """The Worker's query path (doc 04 §8), returning doc ids: project → nprobe centroids by
    int8 dot → Hamming top-400 over sign codes → int8 rescoring in 128-d → top `top`."""
    pq_ = pca.project(q[None, :])
    qq, _ = quantize_i8(pq_)
    cent = ivf.centroids_q.astype(np.int32) @ qq[0].astype(np.int32)
    probes = np.argsort(-cent * ivf.centroids_scale, kind="stable")[:nprobe]
    cand = np.concatenate(
        [np.arange(ivf.first_doc[c], ivf.first_doc[c + 1]) for c in probes]
    ).astype(np.int64)
    if len(cand) == 0:
        return cand
    qcode = sign_codes(q[None, :])[0]
    ham = _POP8[np.bitwise_xor(ivf.codes[cand], qcode)].sum(axis=1)
    keep = cand[np.argsort(ham, kind="stable")[:HAMMING_KEEP]]
    score = (ivf.v_q[keep].astype(np.int32) @ qq[0].astype(np.int32)) * ivf.v_scale[keep]
    return keep[np.argsort(-score, kind="stable")[:top]]


def recall_at_100(ivf: Ivf, pca: Pca, x: F32, n_queries: int = 1000, seed: int = 7) -> float:
    """Build gate (doc 04 §8): Recall@100 of `ivf_search` vs exact cosine, using held-out
    paper vectors as queries (the query paper itself excluded from both lists)."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(x), size=min(n_queries, len(x)), replace=False)
    doc_of_row = np.empty(len(x), dtype=np.int64)
    doc_of_row[ivf.order] = np.arange(len(x))
    xf = x.astype(np.float32)
    hits = 0
    total = 0
    for r in rows:
        q = xf[r]
        exact = np.argsort(-(xf @ q), kind="stable")
        exact_docs = set(doc_of_row[exact[exact != r][:TOP]].tolist())
        got = ivf_search(ivf, pca, q, top=TOP + 1)
        got_docs = [d for d in got.tolist() if d != doc_of_row[r]][:TOP]
        hits += len(exact_docs.intersection(got_docs))
        total += TOP
    return hits / total
