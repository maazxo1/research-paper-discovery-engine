"""The last ranking test uses its own searches and can be run once."""

import json
from pathlib import Path

import numpy as np
import pytest

from rpde_pipeline.eval import boost
from rpde_pipeline.judge import known
from rpde_pipeline.ltr import confirm


def cands(order: list[int]) -> boost.Candidates:
    n = len(order)
    return boost.Candidates(0, np.array(order), np.arange(n, 0, -1.0), {"cites": np.zeros(n)}, ())


def test_the_verdict_scores_the_given_searches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = list(range(12))
    n = 40
    kq = boost.Queries(
        tuple(range(n)), np.array([known.CITED, 0] * (n // 2)), ("keyword",) * n, (11,) * n
    )
    graded = boost.Queries((0,), np.array([0]), ("keyword",), (0,), ({0: 3},))
    monkeypatch.setattr(boost, "graded_split", lambda _o, _s: graded)
    monkeypatch.setattr(boost, "load", lambda _p: {0: cands(ids)})
    before = {q: cands(ids) for q in range(n)}  # paper 11 is 12th
    after = {q: cands(ids[::-1]) for q in range(n)}  # and now first
    r = boost.verdict(tmp_path, confirm.SETTING, after, {0: cands(ids)}, (kq, before))
    assert r["known_cited"]["n"] == n // 2
    assert (r["known_cited"]["before"], r["known_cited"]["after"]) == (0.0, 1.0)
    assert r["passed"]
    assert [x["level"] for x in r["known_levels"]] == [0]
    back = boost.verdict(tmp_path, confirm.SETTING, before, {0: cands(ids)}, (kq, after))
    assert not back["passed"]


def test_the_gate_runs_once(tmp_path: Path) -> None:
    (tmp_path / "ltr").mkdir()
    (tmp_path / "ltr" / "confirm-gate.json").write_text(json.dumps({}))
    with pytest.raises(RuntimeError, match="once"):
        confirm.gate(tmp_path)
