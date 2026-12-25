"""The ranker on judged labels: label combination, splits, ship gate, end to end."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from rpde_pipeline.judge.run import judgements_path
from rpde_pipeline.ltr import judged, synthetic, train

FEATURES, _ = train.feature_spec()


def _jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_sensible_needs_a_relevant_and_a_non_relevant_paper() -> None:
    assert judged.sensible({1: 3, 2: 0})
    assert not judged.sensible({1: 2, 2: 3})
    assert not judged.sensible({1: 1, 2: 0})


def test_labels_combine_judges_lift_the_source_and_drop_bad_queries(tmp_path: Path) -> None:
    g = tmp_path / "gen"
    _jsonl(
        g / "queries.kept.jsonl",
        [
            {"qid": 1, "cls": "keyword", "bucket": 0, "source": "doc:10", "query": "a"},
            {"qid": 2, "cls": "natural", "bucket": 1, "source": "doc:20", "query": "b"},
            {"qid": 3, "cls": "natural", "bucket": 2, "source": "doc:30", "query": "c"},
        ],
    )
    _jsonl(
        g / "pool.jsonl",
        [{"qid": 1, "doc": d} for d in (10, 11, 12)]
        + [{"qid": 2, "doc": d} for d in (20, 21)]
        + [{"qid": 3, "doc": d} for d in (30, 31)],
    )
    qwen = {(1, 10): 0, (1, 11): 3, (1, 12): 0, (2, 20): 3, (2, 21): 2, (3, 30): 1}
    llama = {(1, 10): 1, (1, 11): 2, (1, 12): 1, (2, 20): 3, (2, 21): 3, (3, 30): 1, (3, 31): 0}
    for model, gr in (("qwen3:8b", qwen), ("llama3.1:8b", llama)):
        _jsonl(
            judgements_path(tmp_path, model, "gen"),
            [{"qid": q, "doc": d, "O": o} for (q, d), o in gr.items()],
        )
    got = judged.labels(tmp_path, "mean (rounded half up)")
    # query 2: every paper relevant (dropped); query 3: qwen never graded doc 31 (dropped)
    assert [q.key for q in got] == [1]
    assert got[0].grades == {10: 2, 11: 3, 12: 1}  # source 10 lifted from 1 to 2


def test_single_judge_rule_reads_only_that_judge(tmp_path: Path) -> None:
    g = tmp_path / "gen"
    _jsonl(
        g / "queries.kept.jsonl",
        [{"qid": 1, "cls": "keyword", "bucket": 0, "source": "doc:10", "query": "a"}],
    )
    _jsonl(g / "pool.jsonl", [{"qid": 1, "doc": d} for d in (10, 11, 12)])
    qwen = {(1, 10): 3, (1, 11): 0, (1, 12): 1}
    _jsonl(
        judgements_path(tmp_path, "qwen3:8b", "gen"),
        [{"qid": q, "doc": d, "O": o} for (q, d), o in qwen.items()],
    )
    # No Llama file at all: the rule must not need it.
    got = judged.labels(tmp_path, "qwen3:8b")
    assert [q.key for q in got] == [1]
    assert got[0].grades == {10: 3, 11: 0, 12: 1}
    with pytest.raises(ValueError, match="unknown judge rule"):
        judged.build(tmp_path, tmp_path / "site", rule="gpt")


def test_splits_are_disjoint_stratified_and_reproducible() -> None:
    qs = [
        judged.LabelledQuery(k, ("natural", "keyword")[k % 2], k % 5, k, "q", {k: 3})
        for k in range(400)
    ]
    a, b = judged.assign_splits(qs), judged.assign_splits(list(reversed(qs)))
    assert a == b
    assert Counter(a.values()) == {"judged-train": 280, "judged-dev": 60, "judged-test": 60}
    for bucket in range(5):
        got = Counter(a[q.key] for q in qs if q.bucket == bucket and q.cls == "natural")
        assert got == {"judged-train": 28, "judged-dev": 6, "judged-test": 6}
    assert judged.assign_splits(qs, seed=1) != a


def test_ship_gate_needs_a_significant_gain_and_no_loss_on_rare_papers() -> None:
    rng = np.random.default_rng(0)
    rrf = rng.random(200) * 0.5
    qb = np.arange(200) % 5
    better = rrf + 0.1
    assert judged.ship_gate(rrf, better, qb).passed
    assert not judged.ship_gate(rrf, rrf + rng.normal(0, 0.05, 200), qb).passed
    worse_low = np.where(np.isin(qb, judged.LOW_STRATA), rrf - 0.05, rrf + 0.3)
    gate = judged.ship_gate(rrf, worse_low, qb)
    assert gate.overall_ltr > gate.overall_rrf and gate.p < 0.05 and not gate.passed
    with pytest.raises(ValueError, match="low-popularity"):
        judged.ship_gate(rrf, better, np.full(200, 4))


def test_concat_keeps_queries_apart() -> None:
    rng = np.random.default_rng(1)
    a, b = (synthetic.make_split(3, FEATURES, rng, pool=4) for _ in range(2))
    c = judged.concat(a, b)
    assert c.sizes.tolist() == [4] * 6
    assert len(set(c.qid.tolist())) == 6


def _dump(ltr: Path, split: str, s: train.Split) -> None:
    np.save(ltr / f"{split}.X.f8.npy", s.x)
    np.save(ltr / f"{split}.ids.i4.npy", np.stack([s.qid, s.doc], axis=1).astype(np.int32))
    (ltr / f"{split}.dump.json").write_text(
        json.dumps({"features": FEATURES, "as_of_year": 2026}), encoding="utf-8"
    )
    rows = []
    for q in range(len(s.sizes)):
        sel = s.qid == q
        grades = {str(int(d)): int(y) for d, y in zip(s.doc[sel], s.y[sel], strict=True)}
        rows.append({"qid": q, "grades": grades, "bucket": q % 5})
    _jsonl(ltr / f"{split}.queries.jsonl", rows)


def test_train_and_gate_ships_a_ranker_that_beats_the_pool_order(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    ltr = tmp_path / "ltr"
    ltr.mkdir()
    for split, n in (
        ("judged-train", 400),
        ("judged-dev", 100),
        ("judged-test", 150),
        ("train", 200),
    ):
        _dump(ltr, split, synthetic.make_split(n, FEATURES, rng))
    rep = judged.train_and_gate(tmp_path)
    assert rep["gate"]["passed"], rep["gate"]
    assert rep["selection"]["chosen"] in rep["versions"]
    assert (ltr / "model" / "model.json").exists()
    assert (ltr / "judged-report.json").exists()
    assert rep["queries"]["citctx_aux"] == 200
    assert rep["aux_query_weight"] == pytest.approx(judged.AUX_SHARE * 400 / 200)
