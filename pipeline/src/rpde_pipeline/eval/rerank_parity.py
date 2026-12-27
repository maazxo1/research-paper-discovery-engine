"""Reranker parity (plan step 3.8): the open-weights BAAI/bge-reranker-base on the local GPU
against Workers AI `@cf/baai/bge-reranker-base`, so the offline rows (G, G1, H) can use the
GPU at no neuron cost and still mean what production does. Same method as the embedder
parity (spike 05): identical inputs, compare per query.

Pass, for every query: the largest absolute score difference ≤ 1e-3, Pearson r ≥ 0.999,
and the same top 5 up to ties within 1e-3. Spearman ρ is reported but does not gate: on a
query with no relevant candidate the sigmoid scores saturate (14 of 25 equal to six
decimals on one CitCtx query), and ρ then ranks float noise (ρ 0.908 there at r 0.999999).
The first version gated on ρ ≥ 0.99; it was replaced after that query, see
docs/results/rerank-parity.md.

Inputs are 8 CitCtx-dev queries × their RRF top 25, with the text the browser sends:
title + ". " + the abstract clipped to 320 characters at a word boundary.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from scipy.stats import spearmanr

from rpde_pipeline.judge.run import texts

log = logging.getLogger(__name__)

MODEL = "BAAI/bge-reranker-base"
QUERIES = 8
DEPTH = 25
SNIPPET = 320
#: Score agreement needed (sigmoid scale, 0..1). The Worker z-scores these before the
#: blend, so a difference this small cannot move an item past one with a real gap.
SCORE_TOL = 1e-3
PEARSON_MIN = 0.999


def clip(text: str, n: int) -> str:
    """As the web app's `clip`: cut at the last space if that keeps more than half."""
    if len(text) <= n:
        return text
    cut = text[:n]
    space = cut.rfind(" ")
    return cut[:space] if space > n / 2 else cut


def rerank_text(title: str, abstract: str) -> str:
    snippet = clip(" ".join(abstract.split()), SNIPPET)
    return title if not snippet else f"{title}. {snippet}"


def cases(out: Path) -> list[tuple[str, list[str]]]:
    ltr = out / "ltr"
    ids = np.load(ltr / "dev.ids.i4.npy")
    queries = {
        json.loads(line)["qid"]: json.loads(line)["query"]
        for line in (ltr / "dev.queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    chosen: list[tuple[int, list[int]]] = []
    for q in sorted(queries)[:QUERIES]:
        docs = ids[ids[:, 0] == q][:DEPTH, 1].tolist()
        if len(docs) == DEPTH:
            chosen.append((q, docs))
    t = texts(out / "docs.parquet", {d for _, ds in chosen for d in ds})
    return [(queries[q], [rerank_text(*t[d]) for d in ds]) for q, ds in chosen]


def local_scores(pairs: Sequence[tuple[str, list[str]]]) -> list[np.ndarray]:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(MODEL, max_length=512)
    return [np.asarray(model.predict([(q, t) for t in ts]), dtype=np.float64) for q, ts in pairs]


def workers_ai_scores(
    pairs: Sequence[tuple[str, list[str]]],
    url: str,
    post: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[list[np.ndarray], float]:
    """Scores from a local `wrangler dev` of tools/spike-ai (its AI binding is remote)."""
    out: list[np.ndarray] = []
    neurons = 0.0
    with httpx.Client(timeout=60) as http:
        for q, ts in pairs:
            body = {"model": "bge-reranker-base", "query": q, "contexts": ts}
            res = post(body) if post else http.post(f"{url}/rerank", json=body).json()
            rows = res["out"]["response"]
            s = np.full(len(ts), np.nan)
            for r in rows:
                s[int(r["id"])] = float(r["score"])
            if np.isnan(s).any():
                raise RuntimeError("Workers AI did not score every text")
            out.append(s)
            usage = res["out"].get("usage") or {}
            neurons += float(usage.get("neurons", 0) or 0)
    return out, neurons


@dataclass(frozen=True, slots=True)
class Parity:
    queries: int
    pairs: int
    max_abs_diff: float
    pearson_min: float
    rho_min: float
    rho_mean: float
    top5_agree: int
    passed: bool


def same_top(x: np.ndarray, y: np.ndarray, k: int = 5, tol: float = SCORE_TOL) -> bool:
    """`y` ranks x's top k first and in x's order, except where scores are within `tol`
    (a tie either way): every pair x orders by more than tol, y must not reverse by more
    than tol, and nothing outside the top k may beat its weakest member by more than tol."""
    top = np.argsort(-x, kind="stable")[:k]
    for a in range(len(top)):
        for b in range(a + 1, len(top)):
            i, j = top[a], top[b]
            if x[i] > x[j] + tol and y[i] < y[j] - tol:
                return False
    rest = np.setdiff1d(np.arange(len(x)), top)
    return not (rest.size and y[rest].max() > y[top].min() + tol)


def compare(a: Sequence[np.ndarray], b: Sequence[np.ndarray]) -> Parity:
    rhos = [float(spearmanr(x, y).statistic) for x, y in zip(a, b, strict=True)]
    rs = [float(np.corrcoef(x, y)[0, 1]) for x, y in zip(a, b, strict=True)]
    diff = max(float(np.abs(x - y).max()) for x, y in zip(a, b, strict=True))
    top5 = sum(same_top(x, y) for x, y in zip(a, b, strict=True))
    return Parity(
        len(rhos),
        sum(len(x) for x in a),
        diff,
        min(rs),
        min(rhos),
        float(np.mean(rhos)),
        top5,
        diff <= SCORE_TOL and min(rs) >= PEARSON_MIN and top5 == len(rhos),
    )


def run(out: Path, url: str, dest: Path) -> Parity:
    pairs = cases(out)
    local = local_scores(pairs)
    remote, neurons = workers_ai_scores(pairs, url)
    p = compare(local, remote)
    rep = {**asdict(p), "model_local": MODEL, "model_workers_ai": "@cf/baai/bge-reranker-base"}
    rep["neurons_reported"] = neurons
    rep["per_query"] = [
        {
            "rho": float(spearmanr(x, y).statistic),
            "pearson": float(np.corrcoef(x, y)[0, 1]),
            "max_abs_diff": float(np.abs(x - y).max()),
            "top5_agree": same_top(x, y),
        }
        for x, y in zip(local, remote, strict=True)
    ]
    dest.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    return p
