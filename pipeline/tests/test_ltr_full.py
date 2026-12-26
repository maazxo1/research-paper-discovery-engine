"""Retraining on the full index: splits stay aligned and tuning is honest."""

import dataclasses

import numpy as np

from rpde_pipeline.ltr import full, train
from rpde_pipeline.ltr.synthetic import make_split

FEATURES, _ = train.feature_spec()


def split(n: int, seed: int = 1) -> train.Split:
    s = make_split(n, FEATURES, np.random.default_rng(seed))
    s.x[:, FEATURES.index("cites_log")] = np.tile(np.arange(30) * 8.0, n)
    return dataclasses.replace(s, relevant=((),) * n)


def test_take_keeps_whole_queries() -> None:
    s = split(6)
    t = full.take(s, np.array([False, True, False, False, True, False]))
    assert full.first(t.qid, t).tolist() == [1, 4]
    assert (t.x[30:] == s.x[120:150]).sum() == (~np.isnan(s.x[120:150])).sum()
    assert t.idcg.tolist() == s.idcg[[1, 4]].tolist()


def test_candidates_use_the_served_citation_levels() -> None:
    s = split(2)
    c = full.candidates_of(s, np.arange(60.0), FEATURES)
    assert sorted(c) == [0, 1]
    assert c[1].model.tolist() == list(range(30, 60))
    # priorLevel(f) = round(f * 15 / 255), as packages/ranking/src/prior.ts
    assert c[0].signal["cites"][[0, 1, 2, 29]].tolist() == [0, 0, 1, 14]


def test_tuning_scores_never_come_from_a_model_that_saw_the_search() -> None:
    d = full.Data(
        FEATURES,
        {
            "judged-train": split(60, 1),
            "judged-dev": split(30, 2),
            "judged-test": split(30, 3),
            "known-tune": split(40, 4),
            "known-confirm": split(10, 5),
        },
    )
    c = full.Candidate("k", 1.0)
    s = d.sets["known-tune"]
    final = full.fit(d, c, s)
    held_out = full.tuning_scores(d, c, final)
    fold = full.folds(len(s.sizes))
    t = full.fit(d, c, full.take(s, fold != 0))
    mine = np.repeat(fold == 0, s.sizes)
    np.testing.assert_allclose(held_out[mine], train.predict(t, full.take(s, fold == 0), FEATURES))
    assert not np.allclose(held_out, train.predict(final, s, FEATURES))


def test_more_citations_never_lower_a_score() -> None:
    d = full.Data(FEATURES, {"judged-train": split(80, 1), "judged-dev": split(30, 2)})
    t = full.fit(d, full.Candidate("g", 0.0), None)
    x = split(20, 6)
    before = train.predict(t, x, FEATURES)
    at = [FEATURES.index(f) for f in full.CITATION]
    x.x[:, at] = np.nan_to_num(x.x[:, at]) + 0.0
    base = train.predict(t, x, FEATURES)
    x.x[:, at] += 0.3
    assert (train.predict(t, x, FEATURES) >= base - 1e-12).all()
    assert before.shape == base.shape
