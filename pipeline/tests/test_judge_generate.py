"""Generated training queries: stratified sources, leak-free exclusions, answer checks,
resumable generation, assembly and the consistency filter."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rpde_pipeline.judge import generate as g
from rpde_pipeline.judge.queries import Vocabulary

ABSTRACT = "We study graph neural networks for molecule property prediction. " * 6


def _docs(path: Path, n: int = 200) -> None:
    pq.write_table(
        pa.table(
            {
                "doc_id": list(range(n)),
                "openalex_id": [f"W{i}" for i in range(n)],
                "title": [f"Graph learning method number {i} for molecules" for i in range(n)],
                "abstract": [ABSTRACT if i % 10 else "short" for i in range(n)],
                "authors": [[f"Ada Lovelace{i}"] for i in range(n)],
                "cited_by": list(range(n)),
            }
        ),
        path,
    )


def test_class_counts_add_up_and_follow_shares() -> None:
    for n in (1, 7, 100, 250):
        c = g.class_counts(n)
        assert sum(c.values()) == n
    assert g.class_counts(100) == {"natural": 35, "keyword": 35, "navigational": 15, "author": 15}


def test_pick_sources_is_even_across_strata_and_skips_excluded(tmp_path: Path) -> None:
    _docs(tmp_path / "docs.parquet")
    excluded = {1, 2, 3}
    src = g.pick_sources(tmp_path / "docs.parquet", excluded, per_bucket=20)
    assert Counter(s.bucket for s in src) == {b: 20 for b in range(5)}
    assert not {s.doc for s in src} & excluded
    assert all(s.doc % 10 for s in src)  # short abstracts are not eligible
    assert Counter(s.cls for s in src)["natural"] == 5 * 7
    assert src == g.pick_sources(tmp_path / "docs.parquet", excluded, per_bucket=20)


def test_pick_sources_refuses_a_thin_stratum(tmp_path: Path) -> None:
    _docs(tmp_path / "docs.parquet", n=50)
    with pytest.raises(ValueError, match="eligible papers"):
        g.pick_sources(tmp_path / "docs.parquet", set(), per_bucket=20)


def test_excluded_docs_cover_every_held_out_set(tmp_path: Path) -> None:
    _docs(tmp_path / "docs.parquet")
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "queries.jsonl").write_text('{"gold": [5, 6]}\n', "utf-8")
    (tmp_path / "citctx").mkdir()
    (tmp_path / "citctx" / "dev.jsonl").write_text('{"grades": {"W7": 3}}\n', "utf-8")
    (tmp_path / "citctx" / "test.jsonl").write_text('{"grades": {"W8": 1, "W999": 3}}\n', "utf-8")
    (tmp_path / "judge").mkdir()
    (tmp_path / "judge" / "queries.jsonl").write_text(
        '{"source": "doc:9"}\n{"source": "citctx:ab"}\n', "utf-8"
    )
    assert g.excluded_docs(tmp_path) == {5, 6, 7, 8, 9}


@pytest.mark.parametrize(
    ("cls", "raw", "want"),
    [
        (
            "natural",
            '{"query": "methods that predict molecular properties with message passing"}',
            True,
        ),
        (
            "natural",
            '{"query": "what does this paper propose for molecules and graphs here"}',
            False,
        ),
        ("natural", '{"query": "too short"}', False),
        ("natural", "not json", False),
        ("natural", '{"query": "find work like graph learning method number 3 please now"}', False),
        ("keyword", '{"query": "molecular property prediction"}', True),
        ("keyword", '{"query": "a sentence that is far too long for keywords."}', False),
    ],
)
def test_accept_checks_answers(cls: str, raw: str, want: bool) -> None:
    got = g.accept(cls, "Graph learning method number 3 for molecules")(raw)
    assert (got is not None) == want


def test_navigational_is_a_leading_fragment() -> None:
    rng = random.Random(1)  # noqa: S311 - test data
    title = "Attention is all you need for sequence transduction tasks"
    for _ in range(20):
        q = g.navigational(title, rng)
        assert title.startswith(q) and len(q.split()) >= 6  # ceil(0.6 * 9)


def test_author_query_uses_surname_and_topic() -> None:
    src = g.Source(1, 0, "author", "Message passing for molecules", ABSTRACT, "Ada Lovelace")
    vocab = Vocabulary({"message": 2.0, "passing": 1.0, "molecules": 3.0})
    assert g.author_query(src, vocab) == "Lovelace message molecules"
    assert g.author_query(g.Source(1, 0, "author", "x", "", ""), vocab) is None


def test_generate_resumes_and_assemble_numbers_queries(tmp_path: Path) -> None:
    _docs(tmp_path / "docs.parquet")
    src = [
        g.Source(10, 0, "natural", "T one two three", ABSTRACT, "A B"),
        g.Source(11, 1, "keyword", "T four five six", ABSTRACT, "A B"),
        g.Source(12, 2, "navigational", "Graph learning method number 12 for molecules", "", "A B"),
        g.Source(13, 3, "natural", "T seven eight nine", ABSTRACT, "A B"),
    ]
    calls: list[int] = []

    def fake(cls: str, title: str, _abstract: str) -> str | None:
        calls.append(1)
        return None if title.endswith("nine") else f"{cls} query"

    assert g.generate(tmp_path, src[:1], fake) == 1
    assert g.generate(tmp_path, src, fake) == 2  # the navigational source needs no LLM
    assert len(calls) == 3
    qs = g.assemble(tmp_path, src)
    assert [(q.qid, q.cls, q.source) for q in qs] == [
        (g.QID_BASE, "natural", "doc:10"),
        (g.QID_BASE + 1, "keyword", "doc:11"),
        (g.QID_BASE + 2, "navigational", "doc:12"),
    ]  # doc 13 got no accepted answer and is left out


def test_consistent_keeps_queries_whose_source_is_a_candidate(tmp_path: Path) -> None:
    gdir = tmp_path / "gen"
    gdir.mkdir()
    qs = [g.GeneratedQuery(g.QID_BASE + i, "keyword", "q", f"doc:{i}", i % 2) for i in range(3)]
    g.write_queries(qs, gdir / "queries.jsonl")
    meta = [{"qid": g.QID_BASE, "source_rank": 4}, {"qid": g.QID_BASE + 1, "source_rank": None}]
    (gdir / "pool.meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta), "utf-8")
    rep = g.consistent(tmp_path)
    assert (rep["queries"], rep["kept"]) == (3, 1)
    kept = [json.loads(x) for x in (gdir / "queries.kept.jsonl").read_text("utf-8").splitlines()]
    assert [k["qid"] for k in kept] == [g.QID_BASE]


def test_sources_round_trip(tmp_path: Path) -> None:
    src = [g.Source(1, 2, "author", "Title", "Abs", "A B")]
    assert g.read_sources(g.write_sources(src, tmp_path / "s.jsonl")) == src
