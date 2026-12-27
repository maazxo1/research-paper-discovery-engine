from __future__ import annotations

import numpy as np
import pytest

from rpde_pipeline.ltr import popularity as pop
from rpde_pipeline.ltr import run, synthetic, train

FEATURES, MONOTONE = train.feature_spec()


def test_percentiles_share_ranks_on_ties_and_keep_order() -> None:
    p = pop.corpus_percentiles(np.array([0, 0, 0, 0, 5, 9, 100, 7]))
    # the four zeros share the mid rank 1.5 of ranks 0..3
    assert p[:4] == pytest.approx([1.5 / 8] * 4)
    assert np.all(np.diff(p[[0, 4, 7, 5, 6]]) > 0)
    assert p.min() >= 0 and p.max() < 1


def test_buckets_cover_equal_corpus_mass() -> None:
    rng = np.random.default_rng(0)
    p = pop.corpus_percentiles(rng.integers(0, 10_000, 50_000))
    counts = np.bincount(pop.bucket_of(p), minlength=pop.BUCKETS)
    assert counts == pytest.approx([10_000] * pop.BUCKETS, rel=0.01)


def test_query_bucket_uses_the_mean_percentile_of_relevant_docs() -> None:
    pct = np.array([0.05, 0.95, 0.5, 0.3])
    qb = pop.query_buckets([(0,), (1,), (0, 1), ()], pct)
    assert qb.tolist() == [0, 4, 2, pop.NO_BUCKET]


def test_balancing_gives_each_bucket_the_same_total_weight() -> None:
    qb = np.array([0] * 80 + [1] * 15 + [4] * 5 + [pop.NO_BUCKET] * 3)
    w = pop.balancing_weights(qb, max_weight=np.inf)
    totals = [w[qb == b].sum() for b in (0, 1, 4)]
    assert totals == pytest.approx([totals[0]] * 3)
    assert w[qb != pop.NO_BUCKET].mean() == pytest.approx(1.0)
    assert np.all(w[qb == pop.NO_BUCKET] == 1.0)


def test_balancing_weights_are_clipped() -> None:
    qb = np.array([0] * 990 + [1] * 10)
    w = pop.balancing_weights(qb, max_weight=10.0)
    assert w.max() <= 10.0 + 1e-9
    assert w.mean() == pytest.approx(1.0)
    # the rare bucket is capped but still weighted far above the common one
    assert w[qb == 1].min() > 5 * w[qb == 0].max()


def test_stratified_mean_is_the_unclipped_weighted_mean() -> None:
    rng = np.random.default_rng(4)
    qb = rng.choice(5, size=400, p=[0.6, 0.2, 0.1, 0.07, 0.03])
    v = rng.random(400) + qb * 0.1
    w = pop.balancing_weights(qb, max_weight=np.inf)
    assert pop.stratified_mean(v, qb) == pytest.approx(float(np.mean(v * w)))
    assert pop.stratified_mean(v, qb) != pytest.approx(float(v.mean()))


def test_row_weights_repeat_query_weights() -> None:
    assert pop.row_weights(np.array([2.0, 0.5]), np.array([3, 1])).tolist() == [2, 2, 2, 0.5]


def test_weighted_fit_trains_and_a_hidden_group_is_never_split_on() -> None:
    rng = np.random.default_rng(2)
    tr = synthetic.make_split(200, FEATURES, rng)
    dev = synthetic.make_split(60, FEATURES, rng)
    hide = frozenset(train.GROUPS["citation graph"])
    w = (np.linspace(0.5, 2.0, len(tr.sizes)), np.ones(len(dev.sizes)))
    t = train.fit(
        run.hidden(tr, FEATURES, hide),
        run.hidden(dev, FEATURES, hide),
        FEATURES,
        MONOTONE,
        weights=w,
    )
    assert t.features == FEATURES  # every column kept, so the model still exports
    gain = dict(zip(t.features, t.booster.feature_importance("gain").tolist(), strict=True))
    assert all(gain[f] == 0 for f in hide)
    assert sum(gain.values()) > 0


def test_small_low_buckets_merge_upward_into_strata() -> None:
    qb = np.array([0] * 1 + [1] * 1 + [2] * 7 + [3] * 173 + [4] * 1818)
    strata = pop.merge_small(qb, min_queries=30)
    assert strata.tolist() == [0, 0, 0, 0, 1]
    merged = pop.apply_strata(np.array([0, 3, 4, pop.NO_BUCKET]), strata)
    assert merged.tolist() == [0, 0, 1, pop.NO_BUCKET]


def test_a_small_top_remainder_joins_the_last_stratum() -> None:
    qb = np.array([0] * 40 + [1] * 40 + [2] * 5)
    assert pop.merge_small(qb, min_queries=30).tolist() == [0, 1, 1, 1, 1]


def test_every_stratum_reaches_the_minimum() -> None:
    rng = np.random.default_rng(9)
    for _ in range(200):
        qb = rng.choice(5, size=int(rng.integers(30, 400)), p=rng.dirichlet(np.ones(5)))
        st = pop.apply_strata(qb, pop.merge_small(qb, min_queries=30))
        assert np.bincount(st).min(initial=30) >= 30 or len(set(st.tolist())) == 1
