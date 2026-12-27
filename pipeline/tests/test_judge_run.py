from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from rpde_pipeline.judge import run
from rpde_pipeline.judge.ollama import Ollama


def _setup(tmp: Path) -> Path:
    (tmp / "judge").mkdir()
    pq.write_table(
        pa.table({"doc_id": [1, 2, 3], "title": ["A", "B", "C"], "abstract": ["x", "", "z"]}),
        tmp / "docs.parquet",
    )
    (tmp / "judge" / "queries.jsonl").write_text(
        json.dumps({"qid": 0, "cls": "keyword", "query": "graph nets", "source": "doc:1"}) + "\n",
        encoding="utf-8",
    )
    (tmp / "judge" / "pool.jsonl").write_text(
        "".join(json.dumps({"qid": 0, "doc": d, "ranks": {"rrf": d}}) + "\n" for d in (1, 2, 3)),
        encoding="utf-8",
    )
    return tmp


def test_judging_is_resumable_and_never_repeats_a_pair(tmp_path: Path) -> None:
    out = _setup(tmp_path)
    calls: list[str] = []

    def post(p: dict[str, Any]) -> dict[str, Any]:
        calls.append(p["messages"][0]["content"])
        return {"message": {"content": json.dumps({"M": 2, "T": 3, "O": len(calls) % 4})}}

    client = Ollama("llama3.1:8b", post=post)
    # Simulate a crash after one pair: the cache already holds it.
    run.judgements_path(out, "llama3.1:8b").write_text(
        json.dumps({"qid": 0, "doc": 1, "M": 0, "T": 0, "O": 0}) + "\n", encoding="utf-8"
    )
    assert run.judge(out, "llama3.1:8b", client) == 2
    assert run.judge(out, "llama3.1:8b", client) == 0
    assert len(calls) == 2
    assert "Passage: B" in calls[0]
    assert run.grades(out, "llama3.1:8b") == {(0, 1): 0, (0, 2): 1, (0, 3): 2}


def test_audit_sample_is_balanced_across_grades() -> None:
    a = {(q, d): (d % 4) for q in range(50) for d in range(40)}
    b = dict(a)
    sample = run.audit_sample(a, b, n=300)
    assert len(sample) == len(set(sample)) == 300
    by_grade = [sum(1 for k in sample if a[k] == g) for g in range(4)]
    assert by_grade == [75, 75, 75, 75]
    assert sample == run.audit_sample(a, b, n=300)


def test_audit_sample_fills_short_strata_from_the_rest() -> None:
    a = {(0, d): (3 if d < 10 else 0) for d in range(500)}
    sample = run.audit_sample(a, dict(a), n=100)
    assert len(sample) == 100
    assert sum(1 for k in sample if a[k] == 3) == 10


def test_report_compares_judges_and_the_human_labels(tmp_path: Path) -> None:
    out = _setup(tmp_path)
    for m, os in (("qwen3:8b", [3, 0, 1]), ("llama3.1:8b", [3, 0, 2])):
        run.judgements_path(out, m).write_text(
            "".join(
                json.dumps({"qid": 0, "doc": d, "M": 0, "T": 0, "O": o}) + "\n"
                for d, o in zip((1, 2, 3), os, strict=True)
            ),
            encoding="utf-8",
        )
    (out / "judge" / "human-labels.jsonl").write_text(
        "".join(json.dumps({"id": f"0:{d}", "grade": g}) + "\n" for d, g in ((1, 3), (2, 0))),
        encoding="utf-8",
    )
    rep = run.report(out)
    assert rep["judge_vs_judge"]["pairs"] == 3
    assert rep["vs_human"]["qwen3:8b"]["pairs"] == 2
    assert rep["vs_human"]["qwen3:8b"]["kappa"] == 1.0
    assert (out / "judge" / "agreement.json").exists()
