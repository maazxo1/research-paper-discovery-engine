"""The citation boost's choice and gate (ADR-047)."""

import json
from pathlib import Path

import numpy as np
import pytest

from rpde_pipeline.eval import boost
from rpde_pipeline.eval.boost import Candidates, Setting
from rpde_pipeline.judge import known


def cand(qid: int, model: list[float], cites: list[int]) -> Candidates:
    n = len(model)
    sig = {"cites": np.array(cites, dtype=float), "pctl": np.zeros(n)}
    return Candidates(qid, np.arange(n) + 100, np.array(model), sig, ())


def test_order_without_boost_is_the_rankers() -> None:
    c = cand(1, [0.1, 0.9, 0.5, 0.9], [15, 0, 0, 0])
    assert boost.order(c, "cites", 0).tolist() == [101, 103, 102, 100]


def test_boost_lifts_cited_papers_and_a_flat_ranker_leaves_only_the_boost() -> None:
    c = cand(1, [0.1, 0.9, 0.5, 0.9], [15, 0, 0, 0])
    assert boost.order(c, "cites", 6)[0] == 100
    assert boost.order(cand(1, [2, 2, 2], [0, 3, 9]), "cites", 1).tolist() == [102, 101, 100]
    assert boost.order(cand(1, [], []), "cites", 1).size == 0


def test_choice_respects_the_graded_limit_and_prefers_the_smaller_boost() -> None:
    def row(beta: float, cited: float, graded: float) -> dict[str, object]:
        return {"ratio": "1", "beta": beta, "cited": cited, "graded": graded}

    rows = [row(0, 0.5, 0.80), row(1, 0.6, 0.796), row(2, 0.6, 0.80), row(3, 0.9, 0.79)]
    assert boost.choose(rows)["beta"] == 1


def write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def out(tmp_path: Path) -> Path:
    """Known searches whose answer is 12th for the ranker and the most cited; graded ones
    whose answer is first either way."""
    model = [float(-i) for i in range(20)]
    cites = [15 if i == 11 else 0 for i in range(20)]
    base = {"model": model, "cites": cites, "pctl": [0] * 20, "lex": [], "dense": []}
    gen = [
        {"qid": i, "cls": "author", "query": "q", "source": "doc:11", "bucket": b}
        for i, b in enumerate([known.CITED] * 60)
    ] + [
        {"qid": 100 + i, "cls": "natural", "query": "q", "source": "doc:0", "bucket": i % 5}
        for i in range(60)
    ]
    write(tmp_path / "gen" / "queries.jsonl", gen)
    judge = [
        {"qid": i, "cls": "natural", "query": "q", "source": "doc:0", "bucket": i % 5, "split": s}
        for i, s in enumerate(["dev"] * 20 + ["test"] * 20)
    ]
    write(tmp_path / "judge" / "queries.jsonl", judge)
    for s, qs in (("gen", gen), ("judge", judge)):
        write(
            tmp_path / s / "boost.r1.jsonl",
            [{"qid": q["qid"], "ids": [*range(20)], **base} for q in qs],
        )
    boost.write_pool(tmp_path, ("1",))
    grades = [
        {"qid": q["qid"], "doc": d, "O": 3 if d == 0 else 0} for q in judge for d in range(20)
    ]
    write(tmp_path / "judge" / "judgements.qwen3_8b.jsonl", grades)
    return tmp_path


def test_tune_and_gate_end_to_end(out: Path) -> None:
    r = boost.tune(out, ("1",))
    assert r["rows"][0]["cited"] == 0.0
    assert r["chosen"]["cited"] == 1.0
    assert r["chosen"]["graded"] == 1.0
    g = boost.gate(out, Setting(r["chosen"]["beta"], r["chosen"]["signal"]))
    assert g["passed"], g["checks"]
    assert (g["known_cited"]["n"], g["known_cited"]["after"]) == (20, 1.0)
    # Strong enough to push the relevant paper off the first place: graded falls, gate fails.
    bad = boost.gate(out, Setting(20.0, "cites"))
    assert not bad["checks"]["graded not worse"]
    assert not bad["passed"]


def test_ungraded_pool_papers_stop_the_evaluation(out: Path) -> None:
    with (out / "judge" / "pool.jsonl").open("a") as f:
        f.write(json.dumps({"qid": 0, "doc": 999}) + "\n")
    with pytest.raises(RuntimeError, match="1 pooled papers"):
        boost.tune(out, ("1",))


def test_rerank_sets_keep_each_query_with_its_own_vector_and_grades(out: Path) -> None:
    rows = [json.loads(x) for x in (out / "judge" / "queries.jsonl").read_text().splitlines()]
    write(out / "judge" / "queries.parsed.jsonl", rows)
    np.save(out / "judge" / "qvec.f4.npy", np.arange(40, dtype=np.float32)[:, None])
    boost.rerank_sets(out)
    test = (out / "ltr" / "judged-test.queries.jsonl").read_text().splitlines()
    assert [json.loads(x)["qid"] for x in test] == list(range(20, 40))
    assert json.loads(test[0])["grades"]["0"] == 3
    assert np.load(out / "ltr" / "judged-test.qvec.f4.npy")[:, 0].tolist() == list(range(20, 40))
