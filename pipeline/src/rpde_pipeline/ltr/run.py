"""`rpde {sample,full} ltr train`: fit, evaluate on CitCtx-test, ablate, export.

Model selection is popularity-stratified (ADR-034, `ltr.popularity`): CitCtx rewards
ranking popular papers first, so candidates are compared on the dev nDCG@10 averaged over
popularity buckets of equal corpus mass, and the plain mean is reported next to it.
LitSearch is never read here.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from rpde_pipeline.config import AS_OF_YEAR
from rpde_pipeline.eval.metrics import randomization_test
from rpde_pipeline.ltr import export, popularity, train

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Candidate:
    name: str
    balanced: bool
    #: Features hidden from training by setting them missing everywhere: the model keeps
    #: every column (as the export requires) but can never split on these.
    hide: frozenset[str] = frozenset()


#: Compared on the stratified dev score; the first is the unweighted model of the first
#: attempt, kept as the reference point.
CANDIDATES = (
    Candidate("unweighted", balanced=False),
    Candidate("balanced", balanced=True),
    Candidate(
        "balanced, no citation graph",
        balanced=True,
        hide=frozenset(train.GROUPS["citation graph"]),
    ),
)


def slug(name: str) -> str:
    return "-".join("".join(ch if ch.isalnum() else " " for ch in name.lower()).split())


def hidden(s: train.Split, features: list[str], hide: frozenset[str]) -> train.Split:
    """`s` with the `hide` columns set missing (NaN)."""
    if not hide:
        return s
    x = s.x.copy()
    x[:, [features.index(f) for f in hide]] = np.nan
    return dataclasses.replace(s, x=x)


def doc_percentiles(docs_parquet: Path) -> np.ndarray:
    """Corpus citation percentile indexed by doc id."""
    t = pq.read_table(docs_parquet, columns=["doc_id", "cited_by"])
    doc = np.asarray(t.column("doc_id").to_numpy(), dtype=np.int64)
    cited = np.nan_to_num(
        np.asarray(t.column("cited_by").to_numpy(zero_copy_only=False), dtype=np.float64)
    )
    pct = np.zeros(int(doc.max()) + 1 if doc.size else 0)
    pct[doc] = popularity.corpus_percentiles(cited)
    return pct


def _scores(name: str, values: np.ndarray, qb: np.ndarray, buckets: np.ndarray) -> dict[str, Any]:
    return {
        "mean": float(values.mean()),
        "stratified": popularity.stratified_mean(values, qb),
        "by_stratum": popularity.by_bucket(values, qb),
        "by_bucket": popularity.by_bucket(values, buckets),
        "name": name,
    }


def train_and_export(out: Path, ablate: bool = True) -> dict[str, Any]:
    ltr = out / "ltr"
    features, monotone = train.feature_spec()
    splits = {s: train.load_split(ltr, s, features) for s in ("train", "dev", "test")}
    for name, s in splits.items():
        dumped = json.loads((ltr / f"{name}.dump.json").read_text(encoding="utf-8"))
        if dumped["as_of_year"] != AS_OF_YEAR:
            raise RuntimeError(f"{name} was dumped as of {dumped['as_of_year']}, not {AS_OF_YEAR}")
        log.info("%s: %d queries, %d rows", name, len(s.sizes), len(s.y))
    tr, dev, test = splits["train"], splits["dev"], splits["test"]

    pct = doc_percentiles(out / "docs.parquet")
    buckets = {k: popularity.query_buckets(s.relevant, pct) for k, s in splits.items()}
    for k, b in buckets.items():
        counts = np.bincount(b[b >= 0], minlength=popularity.BUCKETS).tolist()
        log.info("%s queries per popularity bucket (low to high): %s", k, counts)
    # Strata come from the dev split, whose stratified mean selects the model: a stratum
    # of a handful of queries would make the selection noise (MIN_STRATUM).
    strata = popularity.merge_small(buckets["dev"])
    log.info("bucket -> stratum: %s", strata.tolist())
    qb = {k: popularity.apply_strata(b, strata) for k, b in buckets.items()}
    qw = {k: popularity.balancing_weights(b) for k, b in qb.items()}

    trained: dict[str, train.Trained] = {}
    dev_scores: dict[str, dict[str, Any]] = {}
    for c in CANDIDATES:
        w = (qw["train"], qw["dev"]) if c.balanced else None
        t = train.fit(
            hidden(tr, features, c.hide),
            hidden(dev, features, c.hide),
            features,
            monotone,
            weights=w,
        )
        trained[c.name] = t
        nd = train.ndcg_per_query(train.predict(t, dev, features), dev)
        dev_scores[c.name] = {
            "mean": float(nd.mean()),
            "stratified": popularity.stratified_mean(nd, qb["dev"]),
            "best_iteration": t.best_iteration,
        }
        log.info("dev %s: %s", c.name, dev_scores[c.name])
    chosen = max(CANDIDATES, key=lambda c: dev_scores[c.name]["stratified"])
    model = trained[chosen.name]

    rrf = train.ndcg_per_query(train.pool_order_scores(test), test)
    test_nd = {
        n: train.ndcg_per_query(train.predict(t, test, features), test) for n, t in trained.items()
    }
    # Unclipped balancing weights turn the plain paired test into one on the stratified mean.
    wt = popularity.balancing_weights(qb["test"], max_weight=float("inf"))
    ltr_nd = test_nd[chosen.name]
    report: dict[str, Any] = {
        "queries": {k: len(s.sizes) for k, s in splits.items()},
        "queries_per_bucket": {
            k: np.bincount(b[b >= 0], minlength=popularity.BUCKETS).tolist() for k, b in qb.items()
        },
        "selection": {
            "criterion": "dev nDCG@10, popularity-stratified",
            "dev": dev_scores,
            "chosen": chosen.name,
        },
        "best_iteration": model.best_iteration,
        "test_ndcg10": {
            "rrf": float(rrf.mean()),
            "ltr": float(ltr_nd.mean()),
            "p": randomization_test(rrf, ltr_nd),
        },
        "test_ndcg10_stratified": {
            "rrf": popularity.stratified_mean(rrf, qb["test"]),
            "ltr": popularity.stratified_mean(ltr_nd, qb["test"]),
            "p": randomization_test(rrf * wt, ltr_nd * wt),
        },
        "test_by_candidate": {
            "rrf": _scores("rrf", rrf, qb["test"], buckets["test"]),
            **{n: _scores(n, v, qb["test"], buckets["test"]) for n, v in test_nd.items()},
        },
        "gain_share": train.gain_by_group(model),
    }
    if ablate:
        report["drop_group"] = train.drop_group_ablation(
            tr,
            dev,
            test,
            features,
            monotone,
            ltr_nd,
            weights=(qw["train"], qw["dev"]) if chosen.balanced else None,
            aggregate=lambda v: popularity.stratified_mean(v, qb["test"]),
        )
    rng = np.random.default_rng(3)
    sample = dev.x[rng.choice(len(dev.y), size=min(10_000, len(dev.y)), replace=False)]
    versions: dict[str, str] = {}
    for c in CANDIDATES:
        # The chosen model ships; the others are kept for ablation rows (index builder
        # `--ltr-model ltr/candidates/<slug>`).
        dest = ltr / "model" if c is chosen else ltr / "candidates" / slug(c.name)
        m = export.export(
            trained[c.name],
            features,
            AS_OF_YEAR,
            sample,
            dest,
            {
                "trained_on": "CitCtx-RPDE train; chosen on popularity-stratified dev nDCG@10",
                "candidate": c.name,
                "chosen": c is chosen,
                "test": _scores(c.name, test_nd[c.name], qb["test"], buckets["test"]),
            },
        )
        versions[c.name] = m["model_version"]
    report["candidate_versions"] = versions
    meta = {"model_version": versions[chosen.name]}
    report["model_version"] = meta["model_version"]
    (ltr / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report
