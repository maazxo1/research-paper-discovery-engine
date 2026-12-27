"""Vector-index recall against bytes read (doc 08 §6): how much of the exact top 10 and top 100
the 1-bit cluster files keep, as more clusters are opened. Queries are the LitSearch questions
already embedded by `rpde eval litsearch`; the truth is exact cosine over the float vectors."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

from rpde_pipeline.vectors import TOP, l2n, nearest

log = logging.getLogger("rpde.eval.ivf_curve")

PROBES = (1, 2, 4, 8, 16, 24, 32, 64, 128)
CODE_FILE_OVERHEAD = 32 + 4  # file header + u32 count (packages/index-format, clusterFileBytes)

I64 = npt.NDArray[np.int64]
F32 = npt.NDArray[np.float32]


def code_table(q: F32) -> npt.NDArray[np.float64]:
    """Partial sums per code byte: table[j, b] = the sum of q[8j + i] over the set bits i of b."""
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little")
    return q.reshape(-1, 8).astype(np.float64) @ bits.T.astype(np.float64)


def found_by_probes(
    ranks: I64, scores: npt.NDArray[np.float64], docs: I64, exact: I64, probes: tuple[int, ...]
) -> list[tuple[float, float]]:
    """Share of the exact top 10 and of all of `exact` in the best `TOP` candidates, for each
    probe count. `ranks` is the probe position of each candidate's cluster."""
    out = []
    for p in probes:
        inside = np.flatnonzero(ranks < p)
        best = inside[np.lexsort((docs[inside], -scores[inside]))[:TOP]]
        got = docs[best]
        out.append((float(np.isin(exact[:10], got).mean()), float(np.isin(exact, got).mean())))
    return out


def _raw(profile: Path, name: str) -> npt.NDArray[Any]:
    meta = json.loads((profile / "arrays.json").read_text())[name]
    shape = tuple(meta["shape"])
    return np.memmap(profile / meta["file"], dtype=meta["dtype"], mode="r", shape=shape)


def _doc_of_row(profile: Path) -> I64:
    """The index's doc id of every corpus row (papers are renumbered by cluster)."""
    cols = ["openalex_id", "s2_corpus_id"]
    keys = []
    for name in ("corpus", "docs"):
        t = pq.read_table(profile / f"{name}.parquet", columns=cols)
        keys.append(list(zip(*(t[c].to_pylist() for c in cols), strict=True)))
    doc = {key: i for i, key in enumerate(keys[1])}
    if len(doc) != len(keys[0]):
        raise SystemExit("paper ids are not unique")
    return np.fromiter((doc[k] for k in keys[0]), dtype=np.int64, count=len(keys[0]))


def run(profile: Path, dest: Path) -> dict[str, Any]:
    x = np.load(profile / "vectors.f16.npy", mmap_mode="r")
    queries = l2n(np.load(profile / "eval" / "query-vectors.f32.npy").astype(np.float32))
    log.info("exact search: %d queries, %d papers", len(queries), len(x))
    exact = _doc_of_row(profile)[nearest(x, queries, TOP)[0]]
    cents = _raw(profile, "centroids_q").astype(np.float64)
    scale = _raw(profile, "centroids_scale").astype(np.float64)
    first = _raw(profile, "first_doc").astype(np.int64)
    codes = np.asarray(_raw(profile, "codes"))
    sizes = np.diff(first)
    probes = tuple(p for p in PROBES if p <= len(sizes))
    kept = np.zeros((len(queries), len(probes), 2))
    read = np.zeros((len(queries), len(probes)))
    column = np.arange(codes.shape[1])
    for r, q in enumerate(queries):
        order = np.argsort(-(cents @ q.astype(np.float64)) * scale, kind="stable")[: probes[-1]]
        docs = np.concatenate([np.arange(first[c], first[c + 1]) for c in order])
        ranks = np.repeat(np.arange(len(order)), sizes[order])
        scores = code_table(q)[column, codes[docs]].sum(axis=1)
        kept[r] = found_by_probes(ranks, scores, docs, exact[r], probes)
        file_bytes = np.cumsum(CODE_FILE_OVERHEAD + sizes[order] * codes.shape[1])
        read[r] = [file_bytes[p - 1] for p in probes]
    result = {
        "papers": len(x),
        "queries": len(queries),
        "clusters": len(sizes),
        "rows": [
            {
                "probes": p,
                "kb_mean": float(read[:, i].mean() / 1024),
                "at_10_in_100": float(kept[:, i, 0].mean()),
                "at_100_in_100": float(kept[:, i, 1].mean()),
            }
            for i, p in enumerate(probes)
        ],
    }
    dest.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result
