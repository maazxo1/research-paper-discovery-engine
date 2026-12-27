"""Known-paper searches (ADR-047): sampling, exclusions, id mapping, splits."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rpde_pipeline.judge import known
from rpde_pipeline.ltr.popularity import BUCKETS

N = 1000


def docs(path: Path) -> Path:
    pq.write_table(
        pa.table(
            {
                "doc_id": pa.array(range(N)),
                "openalex_id": pa.array([10_000 + i if i % 2 else 0 for i in range(N)]),
                "s2_corpus_id": pa.array([50_000 + i for i in range(N)]),
                "title": [f"Learning useful graph structure number {i}" for i in range(N)],
                "abstract": ["x" * (400 if i % 10 else 20) for i in range(N)],
                "authors": [["Ada Lovelace"] if i % 3 else [] for i in range(N)],
                "cited_by": pa.array([i * i for i in range(N)]),
            }
        ),
        path,
    )
    return path


def test_pick_is_disjoint_eligible_and_reproducible(tmp_path: Path) -> None:
    d = docs(tmp_path / "docs.parquet")
    skip = {known._norm("Learning useful graph structure number 999")}
    a = known.pick(d, {998}, skip, per_level=10, n_cited=50)
    assert a == known.pick(d, {998}, skip, per_level=10, n_cited=50)
    ids = [s.doc for s in a]
    assert len(set(ids)) == len(ids) == 100
    assert not {998, 999} & set(ids)
    assert all(len(s.abstract) == 400 for s in a)
    counts = Counter(s.bucket for s in a)
    assert counts == {known.CITED: 50, **dict.fromkeys(range(BUCKETS), 10)}
    assert {s.cls for s in a} == {"natural", "keyword", "author"}


def test_cited_group_follows_citations() -> None:
    rng = np.random.default_rng(1)
    rows = np.arange(4)
    first = Counter(
        int(known.proportional(rows, np.array([0, 1, 1, 8]), 1, rng)[0]) for _ in range(4000)
    )
    assert first[0] == 0
    assert 0.77 < first[3] / 4000 < 0.83
    with pytest.raises(ValueError, match="only 1 rows"):
        known.proportional(rows, np.array([0, 0, 0, 1]), 2, rng)


def test_reads_the_daily_checks_titles() -> None:
    t = known.canary_titles(known.CANARY.read_text(encoding="utf-8"))
    assert "attention is all you need" in t
    assert "inductive representation learning on large graphs" in t
    assert "communication efficient learning of deep networks from decentralized data" in t
    with pytest.raises(RuntimeError, match="format"):
        known.canary_titles("export const CASES = []")


def test_split_is_two_to_one_in_every_group() -> None:
    qs = [{"qid": i, "bucket": i % 3, "cls": "author" if i % 2 else "natural"} for i in range(180)]
    s = known.split_of(qs)
    for b in range(3):
        for cls in ("author", "natural"):
            got = Counter(s[int(q["qid"])] for q in qs if q["bucket"] == b and q["cls"] == cls)
            assert got == {known.TUNE: 20, known.CONFIRM: 10}


def test_graded_maps_papers_and_carries_grades_once(tmp_path: Path) -> None:
    old, new = tmp_path / "sample", tmp_path / "full"
    cols = {"openalex_id": [7, 0, 9], "s2_corpus_id": [0, 80, 0]}
    for d, ids in ((old, [0, 1, 2]), (new, [20, 21, 22])):
        d.mkdir()
        t = {
            k: v[:2] + ([99] if d is new and k == "openalex_id" else v[2:]) for k, v in cols.items()
        }
        pq.write_table(pa.table({"doc_id": ids, **t}), d / "docs.parquet")
    (old / "gen").mkdir()
    (old / "ltr").mkdir()
    q = {"qid": 100, "cls": "keyword", "query": "graphs", "source": "doc:1", "bucket": 2}
    (old / "gen" / "queries.kept.jsonl").write_text(json.dumps(q) + "\n")
    row = {"qid": 0, "key": "100", "query": "graphs", "cls": "keyword", "bucket": 2}
    (old / "ltr" / "judged-dev.queries.jsonl").write_text(json.dumps(row) + "\n")
    g = [{"qid": a, "doc": d, "M": 1, "T": 1, "O": d} for a, d in ((100, 0), (100, 2), (5, 0))]
    (old / "gen" / "judgements.qwen3_8b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in g))
    first = known.graded(new, old, "qwen3:8b")
    assert first == {"queries": 1, "grades_carried": 1, "papers_not_in_index": 1}
    assert known.graded(new, old, "qwen3:8b")["grades_carried"] == 0
    out = json.loads((new / "judge" / "queries.jsonl").read_text())
    assert (out["source"], out["split"]) == ("doc:21", "dev")
    kept = json.loads((new / "judge" / "judgements.qwen3_8b.jsonl").read_text())
    assert (kept["doc"], kept["O"]) == (20, 0)
