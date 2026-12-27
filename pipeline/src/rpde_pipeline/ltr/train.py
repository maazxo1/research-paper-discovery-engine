"""LightGBM LambdaMART on the CitCtx training data (doc 06 §5, plan step 3.7).

Train on `train`, stop early on `dev` (nDCG@10), report on `test`; LitSearch is never seen.
Features come from `ltr.ts dump` in the order of `packages/ranking/features.json`, which
also lists the features the model may only use increasingly (monotone constraints).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.config import REPO

log = logging.getLogger(__name__)

FEATURES_JSON = REPO / "packages" / "ranking" / "features.json"
MAX_TREES = 120
EVAL_AT = 10

#: Feature groups for the drop-group ablation (RQ2, doc 08).
GROUPS: dict[str, tuple[str, ...]] = {
    "lexical": ("lex_rank", "lex_score_norm", "lex_present", "title_coverage", "title_all"),
    "dense": ("dense_rank", "dense_cos", "dense_present"),
    "fusion": ("rrf", "n_lists"),
    "query": ("query_terms", "query_idf_max", "query_class"),
    "citation graph": ("cites_log", "velocity", "citerank_p", "pagerank_p", "cite_pctl_age"),
    "metadata": (
        "venue_prior",
        "age_years",
        "is_oa",
        "is_preprint",
        "survey_title",
        "has_abstract",
        "retracted",
    ),
}


def feature_spec(path: Path = FEATURES_JSON) -> tuple[list[str], list[str]]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    return list(spec["features"]), list(spec["monotone_increasing"])


@dataclass(frozen=True)
class Split:
    """Rows grouped by query, in the dump's order (each query's fused pool, best first)."""

    x: np.ndarray  # rows x features, float64, NaN = missing
    qid: np.ndarray  # int64 per row
    doc: np.ndarray  # int64 per row
    y: np.ndarray  # graded label per row (0, 1, 3)
    sizes: np.ndarray  # rows per query, in order
    #: Ideal DCG@k per query over *all* its graded documents, also those outside the pool,
    #: so a pool that misses the cited paper costs the metric (no inflated nDCG).
    idcg: np.ndarray
    #: Grade-3 documents of each query, in query order (also those outside the pool).
    relevant: tuple[tuple[int, ...], ...] = ()


def dcg_gain(g: np.ndarray) -> np.ndarray:
    return np.asarray(2.0**g - 1.0)


def _idcg(grades: Sequence[int], k: int) -> float:
    g = np.sort(np.asarray(grades, dtype=np.float64))[::-1][:k]
    return float(np.sum(dcg_gain(g) / np.log2(np.arange(2, g.size + 2))))


def load_split(ltr_dir: Path, split: str, features: Sequence[str], k: int = EVAL_AT) -> Split:
    meta = json.loads((ltr_dir / f"{split}.dump.json").read_text(encoding="utf-8"))
    if meta["features"] != list(features):
        raise RuntimeError(f"{split}: dumped features {meta['features']} != features.json")
    x = np.load(ltr_dir / f"{split}.X.f8.npy")
    ids = np.load(ltr_dir / f"{split}.ids.i4.npy").astype(np.int64)
    grades: dict[int, dict[int, int]] = {}
    with (ltr_dir / f"{split}.queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                grades[int(r["qid"])] = {int(d): int(g) for d, g in r["grades"].items()}
    qid, doc = ids[:, 0], ids[:, 1]
    y = np.fromiter(
        (grades[q].get(d, 0) for q, d in zip(qid.tolist(), doc.tolist(), strict=True)),
        dtype=np.int64,
        count=len(qid),
    )
    # Queries appear as contiguous runs; an empty pool contributes no rows.
    change = np.flatnonzero(np.diff(qid)) + 1
    starts = np.concatenate([[0], change]) if len(qid) else np.zeros(0, dtype=np.int64)
    sizes = np.diff(np.concatenate([starts, [len(qid)]])).astype(np.int64)
    order_q = qid[starts]
    if len(set(order_q.tolist())) != len(order_q):
        raise RuntimeError(f"{split}: a query's rows are not contiguous")
    idcg = np.array([_idcg(list(grades[int(q)].values()), k) for q in order_q])
    relevant = tuple(tuple(sorted(d for d, g in grades[int(q)].items() if g == 3)) for q in order_q)
    return Split(x, qid, doc, y, sizes, idcg, relevant)


def ndcg_per_query(scores: np.ndarray, s: Split, k: int = EVAL_AT) -> np.ndarray:
    """nDCG@k of each query when its pool is ordered by `scores` (ties: pool order)."""
    out = np.zeros(len(s.sizes))
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    start = 0
    for i, n in enumerate(s.sizes.tolist()):
        sc = scores[start : start + n]
        order = np.lexsort((np.arange(n), -sc))[:k]
        gains = dcg_gain(s.y[start : start + n][order].astype(np.float64))
        out[i] = float(gains @ disc[: gains.size]) / s.idcg[i] if s.idcg[i] > 0 else 0.0
        start += n
    return out


def pool_order_scores(s: Split) -> np.ndarray:
    """The served RRF order (rows are dumped best first): a baseline that needs no model."""
    pos = np.concatenate([np.arange(n) for n in s.sizes.tolist()]) if len(s.sizes) else s.y
    return -pos.astype(np.float64)


def params(features: Sequence[str], monotone: Sequence[str], seed: int = 13) -> dict[str, Any]:
    mono = set(monotone)
    return {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [EVAL_AT],
        "lambdarank_truncation_level": 20,
        "label_gain": [float(2**g - 1) for g in range(4)],
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "monotone_constraints": [1 if f in mono else 0 for f in features],
        "monotone_constraints_method": "intermediate",
        # Reproducible: fixed seed, single thread order, no GPU.
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 4,
        "verbosity": -1,
    }


def _trainable(s: Split) -> np.ndarray:
    """Row mask of queries with a relevant document in the pool: others carry no gradient."""
    keep = np.zeros(len(s.y), dtype=bool)
    start = 0
    for n in s.sizes.tolist():
        if s.y[start : start + n].max(initial=0) > 0:
            keep[start : start + n] = True
        start += n
    return keep


def _dataset(
    s: Split,
    cols: Sequence[int],
    names: Sequence[str],
    reference: Any = None,
    query_weights: np.ndarray | None = None,
) -> Any:
    import lightgbm as lgb

    from rpde_pipeline.ltr.popularity import row_weights

    keep = _trainable(s)
    sizes = [n for n, st in zip(s.sizes.tolist(), _starts(s), strict=True) if keep[st]]
    weight = None if query_weights is None else row_weights(query_weights, s.sizes)[keep]
    return lgb.Dataset(
        s.x[keep][:, cols],
        label=s.y[keep],
        group=sizes,
        weight=weight,
        feature_name=list(names),
        reference=reference,
        free_raw_data=False,
    )


def _starts(s: Split) -> list[int]:
    return (
        np.concatenate([[0], np.cumsum(s.sizes)[:-1]]).astype(int).tolist() if len(s.sizes) else []
    )


@dataclass(frozen=True)
class Trained:
    booster: Any
    best_iteration: int
    features: list[str]
    params: dict[str, Any]


def fit(
    train: Split,
    dev: Split,
    features: Sequence[str],
    monotone: Sequence[str],
    drop: frozenset[str] = frozenset(),
    weights: tuple[np.ndarray, np.ndarray] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Trained:
    """`weights`: per-query weights of (train, dev), e.g. popularity balancing; the dev
    weights also weight the early-stopping nDCG. `overrides` replace LightGBM parameters
    (e.g. stronger regularisation for a small training set)."""
    import lightgbm as lgb

    cols = [i for i, f in enumerate(features) if f not in drop]
    names = [features[i] for i in cols]
    p = {**params(names, [m for m in monotone if m not in drop]), **(overrides or {})}
    w_train, w_dev = weights if weights is not None else (None, None)
    dtrain = _dataset(train, cols, names, query_weights=w_train)
    ddev = _dataset(dev, cols, names, reference=dtrain, query_weights=w_dev)
    booster = lgb.train(
        p,
        dtrain,
        num_boost_round=MAX_TREES,
        valid_sets=[ddev],
        valid_names=["dev"],
        callbacks=[lgb.early_stopping(20, verbose=False)],
    )
    best = int(booster.best_iteration) or booster.current_iteration()
    log.info(
        "trained %d trees (best iteration %d) on %d features",
        booster.current_iteration(),
        best,
        len(names),
    )
    return Trained(booster, best, names, p)


def predict(t: Trained, s: Split, features: Sequence[str]) -> np.ndarray:
    cols = [features.index(f) for f in t.features]
    return np.asarray(
        t.booster.predict(s.x[:, cols], raw_score=True, num_iteration=t.best_iteration)
    )


def gain_by_group(t: Trained) -> dict[str, float]:
    gain = dict(
        zip(
            t.features,
            t.booster.feature_importance("gain", iteration=t.best_iteration).tolist(),
            strict=True,
        )
    )
    total = sum(gain.values()) or 1.0
    return {g: sum(gain.get(f, 0.0) for f in fs) / total for g, fs in GROUPS.items()}


def drop_group_ablation(
    train: Split,
    dev: Split,
    test: Split,
    features: Sequence[str],
    monotone: Sequence[str],
    full_test: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray] | None = None,
    aggregate: Callable[[np.ndarray], float] = lambda v: float(v.mean()),
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Retrain without each group; test nDCG@10 (as `aggregate` summarises the per-query
    values) and the change from the full model."""
    out: dict[str, dict[str, float]] = {}
    full = aggregate(full_test)
    for g, fs in GROUPS.items():
        t = fit(
            train, dev, features, monotone, drop=frozenset(fs), weights=weights, overrides=overrides
        )
        v = aggregate(ndcg_per_query(predict(t, test, features), test))
        out[g] = {"ndcg10": v, "delta": v - full}
    return out


def summary(rows: Mapping[str, np.ndarray]) -> dict[str, float]:
    return {k: float(v.mean()) for k, v in rows.items()}
