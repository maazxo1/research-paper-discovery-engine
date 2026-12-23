"""The IVF parity fixture shared with the TypeScript dense engine (packages/search).

Python's `ivf_search` is what the build gate measures, so the Worker must rank exactly like
it. `make()` builds a small index and records Python's probe order and top results; the
TypeScript test replays the same inputs. Regenerate with:
    uv run python tests/ivf_parity.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.vectors import build_ivf, code_scores, ivf_search, l2n, probe_order

PATH = Path(__file__).parent / "fixtures" / "ivf-parity.json"
N, DIM, PER_CLUSTER, N_QUERIES, NPROBE, TOP = 480, 1024, 40, 4, 4, 20


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def make() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    centres = rng.normal(size=(8, DIM))
    x = l2n(
        (centres[rng.integers(0, 8, size=N)] + 0.6 * rng.normal(size=(N, DIM))).astype(np.float32)
    )
    years = rng.integers(2000, 2026, size=N).astype(np.int64)
    ivf = build_ivf(x, years, docs_per_cluster=PER_CLUSTER)
    queries = []
    for _ in range(N_QUERIES):
        # Text-like queries: a document direction plus noise, not normalised (the Worker must
        # not depend on query norm).
        q = (
            2.5
            * (x[rng.integers(0, N)] + 0.8 * l2n(rng.normal(size=(1, DIM)).astype(np.float32))[0])
        ).astype(np.float32)
        order, cent = probe_order(ivf, q)
        top = ivf_search(ivf, q, nprobe=NPROBE, top=TOP)
        queries.append(
            {
                "q_f32": _b64(q.astype("<f4")),
                "probe_order": order[:12].tolist(),
                "probe_scores": cent[order[:12]].tolist(),
                "top_ids": top.tolist(),
                "top_scores": code_scores(ivf.codes[top], q).tolist(),
            }
        )
    return {
        "n": N,
        "dim": DIM,
        "nprobe": NPROBE,
        "top": TOP,
        "centroids_i8": _b64(ivf.centroids_q.astype(np.int8)),
        "centroids_scale": ivf.centroids_scale.astype(float).tolist(),
        "first_doc": ivf.first_doc.astype(int).tolist(),
        "codes": _b64(ivf.codes),
        "queries": queries,
    }


def dumps(fixture: dict[str, Any]) -> str:
    return json.dumps(fixture, indent=1) + "\n"


if __name__ == "__main__":
    PATH.write_text(dumps(make()), encoding="utf-8", newline="\n")
    print("wrote", PATH)
