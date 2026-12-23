"""Metrics and significance tests of the evaluation harness (doc 08 §3)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rpde_pipeline.eval.litsearch import paper_slices
from rpde_pipeline.eval.metrics import (
    bootstrap_ci,
    holm,
    ndcg_at,
    randomization_test,
    recall_at,
)

RUN = {1: [5, 9, 7, 3], 2: [8, 1, 2], 3: []}
QRELS = {1: [7, 3], 2: [4], 3: [6]}


def test_recall() -> None:
    assert recall_at(RUN, QRELS, [1, 2, 3], 3).tolist() == [0.5, 0.0, 0.0]
    assert recall_at(RUN, QRELS, [1], 4).tolist() == [1.0]
    assert recall_at({}, QRELS, [1], 20).tolist() == [0.0]


def test_ndcg_binary() -> None:
    # Gold at ranks 3 and 4 out of 2 relevant: DCG = 1/log2(4) + 1/log2(5).
    expected = (1 / math.log2(4) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at(RUN, QRELS, [1], 10)[0] == pytest.approx(expected)
    assert ndcg_at({1: [7, 3]}, QRELS, [1], 10)[0] == pytest.approx(1.0)
    # The ideal DCG counts at most k relevant documents.
    assert ndcg_at({1: [7]}, {1: [7, 3]}, [1], 1)[0] == pytest.approx(1.0)


def test_randomization_detects_a_real_difference_and_not_noise() -> None:
    rng = np.random.default_rng(1)
    a = rng.random(400)
    assert randomization_test(a, a + 0.05, n=2000) < 0.001
    b = a + rng.normal(0, 0.05, 400)
    b -= (b - a).mean()  # identical means
    assert randomization_test(a, b, n=2000) > 0.5
    assert randomization_test(a, a.copy()) == 1.0
    with pytest.raises(ValueError):
        randomization_test(a, a[:10])


def test_bootstrap_ci_covers_the_mean() -> None:
    x = np.random.default_rng(2).random(500)
    lo, hi = bootstrap_ci(x, n=2000)
    assert lo < x.mean() < hi
    assert hi - lo < 0.1


def test_holm() -> None:
    # Classic example: m = 4, sorted p 0.01, 0.02, 0.03, 0.04 → 0.04, 0.06, 0.06, 0.06.
    assert holm([0.03, 0.01, 0.04, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_paper_slices_follow_the_litsearch_convention() -> None:
    queries = [
        {"qid": 1, "query_set": "inline_acl", "specificity": 1},
        {"qid": 2, "query_set": "manual_iclr", "specificity": 0},
        {"qid": 3, "query_set": "inline_nonacl", "specificity": 0},
    ]
    runs = {"X": {1: [7, 3, 0, 0, 0], 2: [4], 3: [1]}}
    cells = paper_slices(runs, QRELS, queries, ["X", "missing"])
    assert set(cells) == {"X"}
    inline_broad, inline_spec5, author_broad, author_spec5, all_broad, all_spec5 = cells["X"]
    assert (inline_broad, inline_spec5) == (0.0, 100.0)
    assert author_broad == 100.0
    assert math.isnan(author_spec5)  # no author-written specific query in this toy set
    assert all_broad == 50.0
    assert all_spec5 == 100.0
