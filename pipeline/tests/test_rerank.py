import json
from pathlib import Path

import numpy as np
import pytest

from rpde_pipeline.eval import rerank as rr

FIXTURE = Path(__file__).parent / "fixtures" / "blend-parity.json"


def test_blend_order_equals_the_workers() -> None:
    # Written by tools/eval-runner/test/blend-parity.test.ts from `blendOrder`.
    cases = json.loads(FIXTURE.read_text())["cases"]
    assert len(cases) >= 20
    for c in cases:
        ce, ltr = np.array(c["ce"], np.float64), np.array(c["ltr"], np.float64)
        assert rr.blend_order(ce, ltr, c["alpha"]) == c["order"]


def _list(qpp: str = "rerank") -> rr.RankedList:
    return rr.RankedList(1, "q", [10, 11, 12, 13], np.array([3.0, 2.0, 1.0]), qpp)


def test_only_the_reranked_page_moves() -> None:
    ce = np.array([0.0, 0.1, 0.9])
    assert rr.reranked(_list(), ce, 0.0) == [10, 11, 12, 13]
    assert rr.reranked(_list(), ce, 1.0) == [12, 11, 10, 13]


def test_graded_ndcg() -> None:
    grades = {10: 3, 11: 0, 12: 1}
    assert rr.graded_ndcg([10, 12, 11], grades) == pytest.approx(1.0)
    want = (1 / np.log2(3) * 7 + 1) / (7 + 1 / np.log2(3))
    assert rr.graded_ndcg([12, 10], grades) == pytest.approx(want)
    assert rr.graded_ndcg([99], {10: 0}) == 0.0


def test_card_text_is_the_index_builders_cut() -> None:
    assert rr.cut_at_word("  short  ", 300) == "short"
    assert rr.cut_at_word("alpha beta, gamma", 12) == "alpha beta…"
    assert rr.cut_at_word("a bcdefghijkl", 10) == "a bcdefghi…"  # space too early: hard cut
    assert rr.text_of("T", "", 300) == "T"
    assert rr.text_of("T", "abc", 300) == "T. abc"


def test_choice_breaks_ties_towards_less_reranking() -> None:
    assert rr.choose({0.0: 0.8, 0.5: 0.8}) == 0.0
    assert rr.choose({0.0: 0.8, 0.5: 0.9, 0.7: 0.9}) == 0.5


def test_scores_must_cover_every_list() -> None:
    assert [len(x) for x in rr.per_query([_list(), _list()], np.arange(6.0))] == [3, 3]
    with pytest.raises(ValueError, match="one cross-encoder score"):
        rr.per_query([_list()], np.arange(4.0))
