"""Judge calibration against expert grades: loaders, sampling, resumable grading, report."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rpde_pipeline.judge import calibrate
from rpde_pipeline.judge.calibrate import Pair
from rpde_pipeline.judge.umbrela import Judgement


def _csfcube(root: Path) -> None:
    root.mkdir(parents=True)
    papers = [
        {
            "paper_id": "q1",
            "title": "Query paper",
            "abstract": str(["We study X.", "We use method M.", "M beats Y."]),
            "pred_labels": str(["background_label", "method_label", "result_label"]),
        },
        {
            "paper_id": "c1",
            "title": "Cand one",
            "abstract": str(["A.", "B."]),
            "pred_labels": str(["background_label", "method_label"]),
        },
        {
            "paper_id": "c2",
            "title": "Cand two",
            "abstract": str(["C."]),
            "pred_labels": str(["result_label"]),
        },
    ]
    with (root / "abstracts-csfcube-preds.jsonl").open("w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p) + "\n")
    for facet in calibrate.FACET_LABELS:
        anns = {
            "q1": {
                "cands": ["c1", "c2", "missing"],
                "relevance_adju": [3, 0, 1],
                "relevance_ann2": [3, 1, 1],
                "relevance_ann4": [2, 0, 1],
            }
        }
        (root / f"test-pid2anns-csfcube-{facet}.json").write_text(json.dumps(anns), "utf-8")


def _trec(root: Path) -> None:
    root.mkdir(parents=True)
    pq.write_table(
        pa.table({"_id": ["1"], "title": [""], "text": ["origin of covid"]}),
        root / "queries.parquet",
    )
    pq.write_table(
        pa.table({"_id": ["d1", "d2", "d3"], "title": ["T1", None, "T3"], "text": ["x", "y", " "]}),
        root / "corpus.parquet",
    )
    (root / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n1\td1\t2\n1\td2\t0\n1\td3\t1\n1\td4\t-1\n1\tgone\t1\n", "utf-8"
    )


def test_csfcube_pairs_build_facet_queries_and_keep_both_experts(tmp_path: Path) -> None:
    _csfcube(tmp_path / "csfcube")
    pairs = calibrate.csfcube_pairs(tmp_path / "csfcube")
    assert len(pairs) == 6  # 3 facets × 2 known candidates; the missing paper is skipped
    method = [p for p in pairs if p.qid == "q1:method"]
    assert "We use method M." in method[0].query
    assert "M beats Y." not in method[0].query
    c1 = next(p for p in method if p.doc == "c1")
    assert (c1.human, c1.ann1, c1.ann2, c1.abstract) == (3, 3, 2, "A. B.")


def test_trec_covid_drops_unjudged_and_unknown_docs(tmp_path: Path) -> None:
    _trec(tmp_path / "trec-covid")
    pairs = calibrate.trec_covid_pairs(tmp_path / "trec-covid")
    assert [(p.doc, p.human) for p in pairs] == [("d1", 2), ("d2", 0)]
    assert pairs[1].title == "" and pairs[0].query == "origin of covid"


def _pairs(grades: list[int], coll: str = "csfcube") -> list[Pair]:
    return [Pair(coll, f"q{i % 7}", f"d{i}", "q", "t", "a", g, g, g) for i, g in enumerate(grades)]


def test_stratified_caps_each_grade_and_is_reproducible() -> None:
    pairs = _pairs([0] * 500 + [1] * 200 + [3] * 20)
    a = calibrate.stratified(pairs, per_grade=50)
    assert Counter(p.human for p in a) == {0: 50, 1: 50, 3: 20}
    assert a == calibrate.stratified(list(reversed(pairs)), per_grade=50)


def test_to_scale_joins_top_grades_for_trec() -> None:
    assert [calibrate.to_scale(g, "trec-covid") for g in range(4)] == [0, 1, 2, 2]
    assert [calibrate.to_scale(g, "csfcube") for g in range(4)] == [0, 1, 2, 3]


def test_judge_sample_resumes_without_regrading(tmp_path: Path) -> None:
    pairs = _pairs([0, 1, 2, 3])
    dest = tmp_path / "g.jsonl"
    calls: list[str] = []

    def fake(text: str) -> Judgement:
        calls.append(text)
        return Judgement(1, 1, 2)

    assert calibrate.judge_sample(pairs[:2], dest, fake) == 2
    with dest.open("a", encoding="utf-8") as f:
        f.write('{"qid": "q2", "doc"')  # torn by a crash
    assert calibrate.judge_sample(pairs, dest, fake) == 2
    assert len(calls) == 4
    rows = [json.loads(x) for x in dest.read_text("utf-8").splitlines() if x.endswith("}")]
    assert sorted(r["doc"] for r in rows) == ["d0", "d1", "d2", "d3"]


def test_report_scores_rules_and_expert_baseline(tmp_path: Path) -> None:
    human = [0, 0, 1, 1, 2, 2, 3, 3]
    for coll, hs in (("csfcube", human), ("trec-covid", [min(h, 2) for h in human])):
        pairs = _pairs(hs, coll)
        if coll == "csfcube":  # one candidate the second annotator never graded
            pairs[0] = dataclasses.replace(pairs[0], ann2=-1)
        calibrate.write_sample(pairs, calibrate.sample_path(tmp_path, coll))
        # qwen agrees exactly; llama always says one grade higher (capped)
        for model, shift in (("qwen3:8b", 0), ("llama3.1:8b", 1)):
            path = calibrate.grades_path(tmp_path, coll, model)
            with path.open("w", encoding="utf-8") as f:
                for p in pairs:
                    f.write(
                        json.dumps({"qid": p.qid, "doc": p.doc, "O": min(p.human + shift, 3)})
                        + "\n"
                    )
    rep = calibrate.report(tmp_path)
    assert rep["chosen_rule"] == "qwen3:8b"
    cs = rep["collections"]["csfcube"]
    assert cs["rules"]["qwen3:8b"]["kappa"] == pytest.approx(1.0)
    assert cs["rules"]["llama3.1:8b"]["inflation"] > 0.5
    assert cs["rules"]["llama3.1:8b"]["deflation"] == 0
    assert cs["expert_vs_expert"]["kappa"] == pytest.approx(1.0)
    assert cs["expert_vs_expert"]["pairs"] == len(human) - 1
    assert (tmp_path / "calibration" / "report.json").exists()


def test_report_refuses_before_any_grades(tmp_path: Path) -> None:
    for coll in calibrate.SCALE:
        calibrate.write_sample(_pairs([0, 1], coll), calibrate.sample_path(tmp_path, coll))
    with pytest.raises(RuntimeError, match="no pair graded"):
        calibrate.report(tmp_path)
