from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rpde_pipeline.judge import queries


def _inputs(tmp: Path) -> tuple[Path, Path]:
    dev = tmp / "dev.jsonl"
    rows = [
        {
            "qid": f"{i:04x}",
            "text": f"We extend contrastive representation learning number{i} with sparse "
            f"attention "
            f"for graph{i} classification tasks",
        }
        for i in range(400)
    ]
    dev.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    docs = tmp / "docs.parquet"
    pq.write_table(
        pa.table(
            {
                "doc_id": list(range(300)),
                "title": [f"Scalable Graph Learning Method {i} for Proteins" for i in range(300)],
                "authors": [[f"Ada Lovelace{i % 7}"] if i % 3 else [] for i in range(300)],
            }
        ),
        docs,
    )
    return dev, docs


def test_four_classes_in_the_planned_numbers_deterministically(tmp_path: Path) -> None:
    dev, docs = _inputs(tmp_path)
    a = queries.build(dev, docs)
    assert [q.qid for q in a] == list(range(200))
    assert {c: sum(q.cls == c for q in a) for c in queries.COUNTS} == queries.COUNTS
    assert a == queries.build(dev, docs)
    assert a != queries.build(dev, docs, seed=1)


def test_keyword_queries_are_three_informative_words_from_unused_sentences(
    tmp_path: Path,
) -> None:
    dev, docs = _inputs(tmp_path)
    qs = queries.build(dev, docs)
    nl = {q.source for q in qs if q.cls == "natural"}
    kw = [q for q in qs if q.cls == "keyword"]
    assert nl.isdisjoint(q.source for q in kw)
    for q in kw:
        ws = q.query.split()
        assert len(ws) == 3
        assert not any(w.lower() in queries.STOP for w in ws)
    assert all(q.source.startswith(("citctx:", "doc:")) for q in qs)


def test_author_queries_use_a_surname_and_title_words(tmp_path: Path) -> None:
    dev, docs = _inputs(tmp_path)
    for q in queries.build(dev, docs):
        if q.cls == "author":
            surname, *topic = q.query.split()
            assert surname.startswith("Lovelace") and len(topic) == 2


def test_top_words_keep_original_order() -> None:
    idf = {"graph": 1.0, "attention": 5.0, "sparse": 4.0, "learning": 0.5}
    assert queries.top_words("sparse graph attention learning", 2, idf, 9.0) == [
        "sparse",
        "attention",
    ]
    assert queries.top_words("the of and", 3, idf, 9.0) == []
