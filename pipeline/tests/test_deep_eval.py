"""The rules of ADR-058 and ADR-059: what is chosen, what passes, what must stop the run."""

import json
from pathlib import Path

import numpy as np
import pytest

from rpde_pipeline.eval import deep


def row(ndcg: float, recall: float, neurons: float) -> dict[str, float]:
    return {"ndcg10": ndcg, "recall50": recall, "neurons": neurons}


def test_choice_is_the_cheapest_setting_close_to_the_best() -> None:
    table = {
        "best": row(0.800, 0.50, 180),
        "close": row(0.796, 0.495, 70),
        "cheap": row(0.790, 0.50, 20),
        "low recall": row(0.800, 0.40, 10),
    }
    assert deep.choose(table) == "close"


def test_choice_falls_back_to_the_first_page_when_no_setting_leads_both() -> None:
    table = {"precise": row(0.80, 0.40, 100), "broad": row(0.70, 0.60, 50)}
    assert deep.choose(table) == "precise"


def test_every_scored_paper_needs_a_grade() -> None:
    grades = {1: {10: 3, 11: 0}}
    s = deep.score({1: [10, 11]}, grades, [1])
    assert s.means() == {"ndcg10": 1.0, "recall50": 1.0}
    with pytest.raises(SystemExit, match="1 papers without a grade"):
        deep.score({1: [10, 12]}, grades, [1])


def scores(ndcg: float, recall: float, n: int = 60) -> deep.Scores:
    noise = np.linspace(-0.02, 0.02, n)
    return deep.Scores(np.full(n, ndcg) + noise, np.full(n, recall) + noise)


def test_gate_needs_one_clear_gain_and_no_real_loss() -> None:
    base = scores(0.70, 0.50)
    fast = [5000.0] * 60
    assert deep.verdict(base, scores(0.695, 0.60), fast)["passed"]
    assert not deep.verdict(base, scores(0.68, 0.60), fast)["passed"]  # first page got worse
    assert not deep.verdict(base, base, fast)["passed"]  # nothing gained
    assert not deep.verdict(base, scores(0.75, 0.60), [61_000.0] * 60)["passed"]  # too slow


def test_gate_runs_once_and_only_with_the_chosen_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deep, "RESULTS", tmp_path)
    (tmp_path / "deep-tune.json").write_text(json.dumps({"choice": "s2c1e0"}))
    d = tmp_path / "deep"
    d.mkdir()
    (d / "test.jsonl").write_text('{"qid": 1, "query": "q"}\n')
    (d / "test.runs.jsonl").write_text('{"qid": 1, "setting": "s4c1e0", "docs": []}\n')
    with pytest.raises(SystemExit, match="must run with s2c1e0 only"):
        deep.gate(tmp_path)
    (tmp_path / "deep-gate.json").write_text("{}")
    with pytest.raises(SystemExit, match="has run already"):
        deep.gate(tmp_path)


def test_checker_threshold_keeps_precision_and_counts_contradictions() -> None:
    labels = ["SUPPORT"] * 40 + ["CONTRADICT"] * 5 + ["NONE"] * 55
    s = np.array([0.9] * 30 + [0.4] * 10 + [0.6] * 5 + [0.1] * 55)
    picked = deep.pick_threshold(s, labels)
    assert picked is not None
    assert 0.6 < picked.threshold <= 0.9
    assert (picked.accepted, picked.precision, picked.recall) == (30, 1.0, 0.75)
    assert deep.at_threshold(s, labels, 0.5).accepted_contradicted == 5
    assert deep.pick_threshold(np.full(100, 0.5), labels) is None


def test_wilson_lower_bound() -> None:
    assert deep.wilson_lower(90, 100) == pytest.approx(0.8256, abs=1e-3)
    assert deep.wilson_lower(0, 0) == 0.0
