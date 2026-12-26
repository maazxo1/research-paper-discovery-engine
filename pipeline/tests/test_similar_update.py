"""Weekly update of similar papers against a full build (ADR-041)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rpde_pipeline import similar_update
from rpde_pipeline.similar import (
    K_OUT,
    Blend,
    Pairs,
    SimilarPairs,
    candidate_pairs,
    citation_profiles,
    dense_topk,
    emb_scorer,
    select_similar,
    sparse_topk,
)
from rpde_pipeline.similar_update import update_similar

BLEND = Blend((2.0, 3.0, 5.0), -1.0)
FIELDS = ("i", "j", "score", "components", "raw")


def _unit(n: int, dim: int = 12, seed: int = 1) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _full(v: np.ndarray, src: np.ndarray, dst: np.ndarray, blend: Blend = BLEND) -> SimilarPairs:
    n = len(v)
    cocite, coupling = citation_profiles(n, src, dst)
    lists = {
        "cocite": sparse_topk(cocite),
        "coupling": sparse_topk(coupling),
        "emb": dense_topk(v, use_gpu=False),
    }
    return select_similar([candidate_pairs(n, lists, emb_scorer(v))], blend)


NONE = np.zeros(0, np.int64)


def test_text_only_update_equals_a_full_build(monkeypatch: pytest.MonkeyPatch) -> None:
    v = _unit(400)
    monkeypatch.setattr(similar_update, "SCAN_ROWS", 37)
    old = _full(v[:350], NONE, NONE)
    got = update_similar(old, NONE, NONE, v, 350)
    want = _full(v, NONE, NONE)
    assert np.array_equal(got.i, want.i)
    assert np.array_equal(got.j, want.j)
    np.testing.assert_allclose(got.raw, want.raw, atol=1e-5)
    # Some existing papers must have changed, or this proves nothing.
    assert np.any((got.i < 350) & (got.j >= 350))


def test_new_papers_get_their_citation_signals() -> None:
    v = _unit(60)
    # Old paper 3 and new paper 50 share all their references; 7 is unrelated.
    src = np.array([3, 3, 3, 50, 50, 50, 7])
    dst = np.array([20, 21, 22, 20, 21, 22, 30])
    # Citations outweigh the random vectors here, so the shared references must decide.
    citations_first = Blend((20.0, 30.0, 5.0), -1.0)
    old = _full(v[:50], src[src < 50], dst[src < 50], citations_first)
    got = update_similar(old, src, dst, v, 50)
    assert got.j[got.i == 50][0] == 3
    assert got.j[got.i == 3][0] == 50
    comp = int(got.components[(got.i == 3) & (got.j == 50)][0])
    assert (comp >> 2) & 3 > 0  # shared references are recorded as a reason


def test_update_keeps_the_shape_of_a_full_build() -> None:
    v = _unit(300)
    old = _full(v[:250], NONE, NONE)
    got = update_similar(old, NONE, NONE, v, 250)
    assert np.all(np.diff(got.i) >= 0)
    assert np.bincount(got.i).max() <= K_OUT
    same = got.i[1:] == got.i[:-1]
    assert np.all(got.raw[1:][same] <= got.raw[:-1][same])
    assert not np.any(got.i == got.j)
    pairs = got.i.astype(np.int64) * 300 + got.j
    assert len(np.unique(pairs)) == len(pairs)


def test_nothing_new_changes_nothing_and_a_wrong_corpus_is_refused() -> None:
    v = _unit(80)
    old = _full(v, NONE, NONE)
    assert update_similar(old, NONE, NONE, v, 80) is old
    with pytest.raises(ValueError, match="were built for"):
        update_similar(old, NONE, NONE, v, 40)


def test_state_survives_a_round_trip(tmp_path: Path) -> None:
    i = np.array([0, 0, 1], np.int32)
    x = np.array([[0.1, 0, 0.5], [0, 0.4, 0.2], [0.3, 0.2, 0.9]], np.float32)
    sim = select_similar([Pairs(i, np.array([1, 2, 0], np.int32), x)], BLEND)
    sim = replace(sim, report={"blend": {"map": 0.5}}, n=3)
    sim.save(tmp_path / "similar.npz")
    back = SimilarPairs.load(tmp_path / "similar.npz")
    for f in FIELDS:
        assert np.array_equal(getattr(back, f), getattr(sim, f)), f
    assert back.blend == sim.blend
    assert back.scale == sim.scale
    assert back.report == sim.report
    assert back.n == 3
