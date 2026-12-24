from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rpde_pipeline.judge import queries

TOPICS = ["Contrastive Representation", "Sparse Attention", "Graph Classification"]
DISCOURSE = {"show", "shown", "previous", "works", "proposed"}


def _inputs(tmp: Path) -> tuple[Path, Path]:
    dev = tmp / "dev.jsonl"
    rows = [
        {
            "qid": f"{i:04x}",
            "text": "As shown in previous works, we show contrastive representation learning "
            f"with sparse attention for graph classification (variant{i}),, , as in .",
        }
        for i in range(400)
    ]
    dev.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    docs = tmp / "docs.parquet"
    pq.write_table(
        pa.table(
            {
                "doc_id": list(range(300)),
                "title": [f"{TOPICS[i % 3]} Learning for Proteins {i}" for i in range(300)],
                # discourse words: common in abstracts, never in titles
                "abstract": ["We show that the proposed method, shown in previous works"] * 300,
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
    topical = {w.lower() for t in TOPICS for w in t.split()} | {"learning"}
    for q in kw:
        ws = [w.lower() for w in q.query.split()]
        assert len(ws) == 3
        assert set(ws) <= topical, ws
        assert not (set(ws) & (DISCOURSE | queries.STOP))
    assert all(q.source.startswith(("citctx:", "doc:")) for q in qs)


def test_author_queries_use_a_surname_and_title_words(tmp_path: Path) -> None:
    dev, docs = _inputs(tmp_path)
    for q in queries.build(dev, docs):
        if q.cls == "author":
            surname, *topic = q.query.split()
            assert surname.startswith("Lovelace") and len(topic) == 2


def test_vocabulary_keeps_title_words_and_drops_discourse_words() -> None:
    titles = ["Sparse Attention Networks"] * 6 + ["Graph Walks"] * 6 + ["Shown Once"]
    abstracts = ["we show the proposed sparse model, shown in previous works"] * 13
    v = queries.vocabulary(titles, abstracts, min_df=5, min_share=0.02)
    assert {"sparse", "attention", "networks", "graph", "walks"} <= set(v.idf)
    assert not {"shown", "show", "proposed", "previous", "once"} & set(v.idf)


def test_top_keeps_original_order_and_skips_non_topical_words() -> None:
    v = queries.Vocabulary({"graph": 1.0, "attention": 5.0, "sparse": 4.0, "learning": 0.5})
    assert v.top("specifically sparse graph attention learning", 2) == ["sparse", "attention"]
    assert v.top("the of and shown", 3) == []


def test_tidy_removes_marker_debris() -> None:
    assert queries.tidy("Following previous works,,, beside mAP, we") == (
        "Following previous works, beside mAP, we"
    )
    assert queries.tidy("Following,, we encourage") == "Following, we encourage"
    assert queries.tidy("as in [ , ] and () we copy , the boxes .") == (
        "as in and we copy, the boxes."
    )
    assert queries.tidy("methods (, ) such as") == "methods such as"
