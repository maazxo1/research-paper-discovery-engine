"""The learned ranker on judged labels (doc 15 §3 steps 2, 4, 5; ADR-034).

`rpde {sample,full} ltr judged-data --site d` then `rpde {sample,full} ltr judged-train`.

**Labels.** Each kept generated query (`judge/generate.py`) has its pool graded by both
LLM judges; the grades are combined by the rule the expert calibration chose
(`judge/calibrate.py`). The paper the query was written from gets at least grade 2.
Following Semantic Scholar's sensibility check, a query is dropped when its labels make no
sense: every pooled paper graded 2 or more (the query is too vague to rank). Candidates
outside the judged pool count as not relevant, as in TREC pooling, which makes the test
conservative for a ranker that promotes deep candidates.

**Splits.** 70/15/15 by query, stratified by (popularity stratum of the source paper,
query class), deterministic for a seed; each query is in one split only.

**Training.** LambdaMART as in `train.py` with stronger regularisation (a few hundred
queries, not 50k). Candidates: judged only; judged plus CitCtx-train as an auxiliary set
whose total weight is a quarter of the judged queries'; judged without citation-graph
features. Chosen on judged-dev nDCG@10 averaged over popularity strata.

**Ship gate.** On judged-test the ranker must beat the fused order (C0) on nDCG@10 overall
(paired randomisation test, p < 0.05) and must not be worse on the two lowest popularity
strata. Only then is the model exported to `ltr/model`; LitSearch is run once afterwards
and reported whatever it says.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.config import AS_OF_YEAR
from rpde_pipeline.eval.metrics import randomization_test
from rpde_pipeline.judge.calibrate import COMBINE
from rpde_pipeline.judge.jsonlog import read_log
from rpde_pipeline.judge.ollama import JUDGES
from rpde_pipeline.judge.run import judgements_path
from rpde_pipeline.ltr import export, popularity, train
from rpde_pipeline.ltr.run import hidden, slug

log = logging.getLogger(__name__)

SPLITS = ("judged-train", "judged-dev", "judged-test")
#: Of every 20 queries in a (stratum, class) group: 14 train, 3 dev, 3 test.
PATTERN = (14, 3, 3)
SEED = 20261224
SOURCE_MIN_GRADE = 2
DEFAULT_RULE = "mean (rounded half up)"
#: Total weight of the CitCtx auxiliary queries relative to the judged queries.
AUX_SHARE = 0.25
LOW_STRATA = (0, 1)
ALPHA = 0.05
#: A few hundred training queries: smaller trees, more data per leaf, more L2.
OVERRIDES: dict[str, Any] = {
    "num_leaves": 15,
    "max_depth": 5,
    "min_data_in_leaf": 100,
    "lambda_l2": 5.0,
    "feature_fraction": 0.8,
}


@dataclass(frozen=True, slots=True)
class LabelledQuery:
    key: int  # the generated qid
    cls: str
    bucket: int
    source: int
    query: str
    grades: dict[int, int]


def chosen_rule(out: Path) -> str:
    """The combining rule the calibration chose, or the default before it has run."""
    rep = out / "calibration" / "report.json"
    if rep.exists():
        return str(json.loads(rep.read_text(encoding="utf-8"))["chosen_rule"])
    log.warning("no calibration report; combining the judges by %r", DEFAULT_RULE)
    return DEFAULT_RULE


def sensible(grades: Mapping[int, int]) -> bool:
    """Semantic Scholar's check: a query needs a relevant paper and a non-relevant one."""
    return any(g >= 2 for g in grades.values()) and any(g < 2 for g in grades.values())


def labels(out: Path, rule: str) -> list[LabelledQuery]:
    """Graded queries under ``rule``: one judge's name, or a rule combining both."""
    g = out / "gen"
    combine = COMBINE[rule]
    # A single-judge rule needs only that judge's file; the other is never read.
    needed = (rule,) if rule in JUDGES else JUDGES
    by_model = {
        m: {
            (int(r["qid"]), int(r["doc"])): int(r["O"])
            for r in read_log(judgements_path(out, m, "gen"))
        }
        for m in needed
    }
    grades = list(by_model.values())

    def grade(qid: int, d: int) -> int:
        a = by_model.get(JUDGES[0], {}).get((qid, d), 0)
        b = by_model.get(JUDGES[1], {}).get((qid, d), 0)
        return combine(a, b)

    pooled: dict[int, list[int]] = defaultdict(list)
    for r in read_log(g / "pool.jsonl"):
        pooled[int(r["qid"])].append(int(r["doc"]))
    out_q: list[LabelledQuery] = []
    dropped = {"incomplete": 0, "not sensible": 0}
    for q in read_log(g / "queries.kept.jsonl"):
        qid, src = int(q["qid"]), int(str(q["source"]).removeprefix("doc:"))
        docs = pooled.get(qid, [])
        if not docs or any((qid, d) not in gr for gr in grades for d in docs):
            dropped["incomplete"] += 1
            continue
        gq = {d: grade(qid, d) for d in docs}
        gq[src] = max(gq.get(src, 0), SOURCE_MIN_GRADE)
        if not sensible(gq):
            dropped["not sensible"] += 1
            continue
        out_q.append(LabelledQuery(qid, str(q["cls"]), int(q["bucket"]), src, str(q["query"]), gq))
    log.info("judged queries: %d kept, dropped %s", len(out_q), dropped)
    return out_q


def _rank_key(key: int, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def assign_splits(queries: Sequence[LabelledQuery], seed: int = SEED) -> dict[int, str]:
    """Query key → split, stratified by (stratum, class), each group cut 14/3/3 per 20."""
    groups: dict[tuple[int, str], list[int]] = defaultdict(list)
    for q in queries:
        groups[(q.bucket, q.cls)].append(q.key)
    cut = np.cumsum(PATTERN)
    out: dict[int, str] = {}
    for keys in groups.values():
        for i, k in enumerate(sorted(keys, key=lambda k: _rank_key(k, seed))):
            pos = i % int(cut[-1])
            out[k] = SPLITS[int(np.searchsorted(cut, pos, side="right"))]
    return out


def write_splits(out: Path, queries: Sequence[LabelledQuery], seed: int = SEED) -> dict[str, int]:
    """`ltr/judged-*.queries.jsonl` in the format `ltr.ts` and `train.load_split` read."""
    split_of = assign_splits(queries, seed)
    ltr = out / "ltr"
    ltr.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split in SPLITS:
        rows = [q for q in queries if split_of[q.key] == split]
        with (ltr / f"{split}.queries.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for i, q in enumerate(rows):
                r = {
                    "qid": i,
                    "key": str(q.key),
                    "split": split,
                    "query": q.query,
                    "grades": {str(d): g for d, g in q.grades.items()},
                    "cls": q.cls,
                    "bucket": q.bucket,
                }
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[split] = len(rows)
    return counts


def build(out: Path, site: Path, rule: str | None = None) -> dict[str, int]:
    """Labels → split files → features. ``rule`` overrides the calibration's choice."""
    from rpde_pipeline.ltr.data import dump_split

    picked = chosen_rule(out)
    used = rule or picked
    if used not in COMBINE:
        raise ValueError(f"unknown judge rule {used!r}; one of {sorted(COMBINE)}")
    if used != picked:
        log.warning("judge rule %r overrides the calibration's choice %r", used, picked)
    counts = write_splits(out, labels(out, used))
    (out / "ltr").mkdir(parents=True, exist_ok=True)
    (out / "ltr" / "judged-labels.json").write_text(
        json.dumps({"rule": used, "calibration_choice": picked, "queries": counts}, indent=1)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for split in SPLITS:
        dump_split(out, site, split)
    return counts


def query_buckets(ltr: Path, split: str, s: train.Split) -> np.ndarray:
    """Source-paper popularity stratum of each query, in the split's query order."""
    b = {int(r["qid"]): int(r["bucket"]) for r in read_log(ltr / f"{split}.queries.jsonl")}
    starts = np.concatenate([[0], np.cumsum(s.sizes)[:-1]]).astype(np.int64)
    return np.array([b[int(s.qid[st])] for st in starts[: len(s.sizes)]], dtype=np.int64)


def concat(a: train.Split, b: train.Split) -> train.Split:
    """Two splits as one training set (b's query ids shifted clear of a's)."""
    shift = int(a.qid.max()) + 1 if len(a.qid) else 0
    return train.Split(
        np.vstack([a.x, b.x]),
        np.concatenate([a.qid, b.qid + shift]),
        np.concatenate([a.doc, b.doc]),
        np.concatenate([a.y, b.y]),
        np.concatenate([a.sizes, b.sizes]),
        np.concatenate([a.idcg, b.idcg]),
        a.relevant + b.relevant,
    )


@dataclass(frozen=True)
class Gate:
    passed: bool
    overall_rrf: float
    overall_ltr: float
    p: float
    low_rrf: float
    low_ltr: float


def ship_gate(rrf: np.ndarray, ltr: np.ndarray, qb: np.ndarray, alpha: float = ALPHA) -> Gate:
    low = np.isin(qb, LOW_STRATA)
    if not low.any():
        raise ValueError("ship gate: no test query in the low-popularity strata")
    p = randomization_test(rrf, ltr)
    lr, ll = float(rrf[low].mean()), float(ltr[low].mean())
    passed = bool(ltr.mean() > rrf.mean() and p < alpha and ll >= lr)
    return Gate(passed, float(rrf.mean()), float(ltr.mean()), p, lr, ll)


def train_and_gate(out: Path) -> dict[str, Any]:
    ltr = out / "ltr"
    features, monotone = train.feature_spec()
    sp = {s: train.load_split(ltr, s, features) for s in SPLITS}
    for name in SPLITS:
        dumped = json.loads((ltr / f"{name}.dump.json").read_text(encoding="utf-8"))
        if dumped["as_of_year"] != AS_OF_YEAR:
            raise RuntimeError(f"{name} was dumped as of {dumped['as_of_year']}, not {AS_OF_YEAR}")
    tr, dev, test = (sp[s] for s in SPLITS)
    qb = {s: query_buckets(ltr, s, sp[s]) for s in SPLITS}
    aux = train.load_split(ltr, "train", features)
    aux_w = AUX_SHARE * len(tr.sizes) / max(len(aux.sizes), 1)
    with_aux = concat(tr, aux)
    w_aux = np.concatenate([np.ones(len(tr.sizes)), np.full(len(aux.sizes), aux_w)])
    ones_dev = np.ones(len(dev.sizes))
    hide_graph = frozenset(train.GROUPS["citation graph"])

    candidates: dict[str, tuple[train.Split, train.Split, np.ndarray]] = {
        "judged": (tr, dev, np.ones(len(tr.sizes))),
        "judged + CitCtx auxiliary": (with_aux, dev, w_aux),
        "judged, no citation graph": (
            hidden(tr, features, hide_graph),
            hidden(dev, features, hide_graph),
            np.ones(len(tr.sizes)),
        ),
    }
    trained: dict[str, train.Trained] = {}
    dev_scores: dict[str, dict[str, float]] = {}
    for name, (t_split, d_split, w) in candidates.items():
        t = train.fit(
            t_split, d_split, features, monotone, weights=(w, ones_dev), overrides=OVERRIDES
        )
        trained[name] = t
        nd = train.ndcg_per_query(train.predict(t, dev, features), dev)
        dev_scores[name] = {
            "mean": float(nd.mean()),
            "stratified": popularity.stratified_mean(nd, qb["judged-dev"]),
            "best_iteration": float(t.best_iteration),
        }
        log.info("judged-dev %s: %s", name, dev_scores[name])
    chosen = max(dev_scores, key=lambda n: dev_scores[n]["stratified"])
    rrf = train.ndcg_per_query(train.pool_order_scores(test), test)
    test_nd = {
        n: train.ndcg_per_query(train.predict(t, test, features), test) for n, t in trained.items()
    }
    gate = ship_gate(rrf, test_nd[chosen], qb["judged-test"])
    report: dict[str, Any] = {
        "queries": {s: len(sp[s].sizes) for s in SPLITS} | {"citctx_aux": len(aux.sizes)},
        "aux_query_weight": aux_w,
        "overrides": OVERRIDES,
        "selection": {
            "criterion": "judged-dev nDCG@10, popularity-stratified",
            "dev": dev_scores,
            "chosen": chosen,
        },
        "test_ndcg10": {
            "rrf": float(rrf.mean()),
            **{n: float(v.mean()) for n, v in test_nd.items()},
        },
        "test_by_stratum": {
            "rrf": popularity.by_bucket(rrf, qb["judged-test"]),
            **{n: popularity.by_bucket(v, qb["judged-test"]) for n, v in test_nd.items()},
        },
        "gate": dataclasses.asdict(gate),
        "gain_share": train.gain_by_group(trained[chosen]),
    }
    rng = np.random.default_rng(3)
    sample = dev.x[rng.choice(len(dev.y), size=min(10_000, len(dev.y)), replace=False)]
    for name, t in trained.items():
        ships = gate.passed and name == chosen
        dest = ltr / "model" if ships else ltr / "judged-candidates" / slug(name)
        m = export.export(
            t,
            features,
            AS_OF_YEAR,
            sample,
            dest,
            {
                "trained_on": "judged generated queries (doc 15); chosen on stratified judged-dev",
                "candidate": name,
                "chosen": name == chosen,
                "ship_gate": dataclasses.asdict(gate),
            },
        )
        report.setdefault("versions", {})[name] = m["model_version"]
    (ltr / "judged-report.json").write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return report
