from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rpde_pipeline.ltr import data, export, synthetic, train

FEATURES, MONOTONE = train.feature_spec()


def _write_dump(tmp: Path, split: str, s: train.Split, grades: dict[int, dict[int, int]]) -> None:
    np.save(tmp / f"{split}.X.f8.npy", s.x)
    np.save(tmp / f"{split}.ids.i4.npy", np.stack([s.qid, s.doc], axis=1).astype(np.int32))
    (tmp / f"{split}.dump.json").write_text(
        json.dumps({"features": FEATURES, "as_of_year": 2026}), encoding="utf-8"
    )
    with (tmp / f"{split}.queries.jsonl").open("w", encoding="utf-8") as f:
        for q, g in grades.items():
            f.write(json.dumps({"qid": q, "grades": {str(d): v for d, v in g.items()}}) + "\n")


def test_feature_spec_matches_groups() -> None:
    grouped = [f for fs in train.GROUPS.values() for f in fs]
    assert sorted(grouped) == sorted(FEATURES)
    assert len(grouped) == len(set(grouped))
    assert set(MONOTONE) <= set(FEATURES)


def test_ndcg_counts_relevant_documents_outside_the_pool() -> None:
    # One query, pool of 3: the cited paper (3) is at position 2; a co-cited paper (1) is
    # graded but not in the pool, so the ideal includes it.
    s = train.Split(
        x=np.zeros((3, len(FEATURES))),
        qid=np.zeros(3, dtype=np.int64),
        doc=np.array([5, 6, 7]),
        y=np.array([0, 3, 0]),
        sizes=np.array([3]),
        idcg=np.array([train._idcg([3, 1], 10)]),
    )
    got = train.ndcg_per_query(np.array([3.0, 2.0, 1.0]), s)[0]
    ideal = 7 / np.log2(2) + 1 / np.log2(3)
    assert got == pytest.approx((7 / np.log2(3)) / ideal)
    assert train.ndcg_per_query(np.array([1.0, 2.0, 0.0]), s)[0] == pytest.approx(7 / ideal)
    # The pool-order baseline keeps the dumped order.
    assert train.ndcg_per_query(train.pool_order_scores(s), s)[0] == pytest.approx(got)


def test_load_split_labels_rows_from_grades(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    s = synthetic.make_split(4, FEATURES, rng, pool=5)
    grades = {q: {1: 3, 4: 1, 99: 1} for q in range(4)}
    _write_dump(tmp_path, "dev", s, grades)
    got = train.load_split(tmp_path, "dev", FEATURES)
    assert got.sizes.tolist() == [5, 5, 5, 5]
    assert got.y[:5].tolist() == [0, 3, 0, 0, 1]
    assert got.idcg[0] == pytest.approx(train._idcg([3, 1, 1], 10))
    assert got.relevant == ((1,),) * 4
    (tmp_path / "dev.dump.json").write_text(json.dumps({"features": ["x"]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="features"):
        train.load_split(tmp_path, "dev", FEATURES)


@pytest.fixture(scope="module")
def trained() -> tuple[train.Trained, train.Split]:
    rng = np.random.default_rng(1)
    tr = synthetic.make_split(300, FEATURES, rng)
    dev = synthetic.make_split(80, FEATURES, rng)
    return train.fit(tr, dev, FEATURES, MONOTONE), dev


def test_lambdamart_learns_the_signal(trained: tuple[train.Trained, train.Split]) -> None:
    model, dev = trained
    learned = train.ndcg_per_query(train.predict(model, dev, FEATURES), dev).mean()
    # Synthetic pools are in random order, so the pool order is a random baseline.
    baseline = train.ndcg_per_query(train.pool_order_scores(dev), dev).mean()
    assert learned > baseline + 0.2
    share = train.gain_by_group(model)
    assert share["lexical"] + share["citation graph"] + share["fusion"] > 0.7
    assert sum(share.values()) == pytest.approx(1.0)


def test_monotone_features_never_lower_the_score(
    trained: tuple[train.Trained, train.Split],
) -> None:
    model, dev = trained
    x = dev.x[:200].copy()
    for name in MONOTONE:
        j = FEATURES.index(name)
        lo, hi = x.copy(), x.copy()
        lo[:, j], hi[:, j] = 0.1, 0.9
        s_lo = model.booster.predict(lo, raw_score=True, num_iteration=model.best_iteration)
        s_hi = model.booster.predict(hi, raw_score=True, num_iteration=model.best_iteration)
        assert np.all(s_hi >= s_lo - 1e-12), name


def test_export_stops_at_best_iteration_and_writes_parity(
    trained: tuple[train.Trained, train.Split], tmp_path: Path
) -> None:
    model, dev = trained
    meta = export.export(model, FEATURES, 2026, dev.x[:300], tmp_path)
    saved = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
    assert len(saved["dump"]["tree_info"]) == model.best_iteration
    assert saved["meta"] == meta
    assert meta["model_version"] == export.model_version(saved["dump"])
    x = np.load(tmp_path / "parity.X.f8.npy")
    y = np.load(tmp_path / "parity.y.f8.npy")[:, 0]
    assert x.shape[1] == len(FEATURES) and len(y) == len(x)
    assert np.isnan(x).all(axis=1).any() and (x == 0).all(axis=1).any()
    # Rows with a feature exactly at a split threshold are present.
    th = export.split_thresholds(saved["dump"])
    at = {(f, t) for f, t in th}
    assert any((f, float(r[f])) in at for r in x[300:400] for f in range(x.shape[1]))
    want = model.booster.predict(x, raw_score=True, num_iteration=model.best_iteration)
    np.testing.assert_array_equal(y, want)


def test_export_refuses_a_partial_feature_set(
    trained: tuple[train.Trained, train.Split], tmp_path: Path
) -> None:
    model, dev = trained
    with pytest.raises(ValueError, match="every feature"):
        export.export(model, FEATURES[:-1], 2026, dev.x[:10], tmp_path)


def test_map_queries_moves_grades_onto_doc_ids(tmp_path: Path) -> None:
    src = tmp_path / "in.jsonl"
    rows = [
        {"qid": "00ab", "split": "dev", "text": "x y z w", "grades": {"W11": 3}},
        {"qid": "1f", "split": "dev", "text": "a b c d", "grades": {"W10": 3, "W11": 1}},
        {"qid": "2e", "split": "dev", "text": "e f g h", "grades": {"W12": 3, "W10": 1}},
    ]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    dest = tmp_path / "out.jsonl"
    stats = data.map_queries(src, dest, {10: 0, 11: 7})
    out = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()]
    # Query "2e"'s cited paper is not in the index: dropped, and counted. Kept queries get
    # dense int qids (the dump stores them as int32); the source id stays as `key`.
    assert out == [
        {"qid": 0, "key": "00ab", "split": "dev", "query": "x y z w", "grades": {"7": 3}},
        {"qid": 1, "key": "1f", "split": "dev", "query": "a b c d", "grades": {"0": 3, "7": 1}},
    ]
    assert stats == data.MapStats(queries_in=3, queries_out=2, targets_missing=1)
