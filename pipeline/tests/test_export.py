"""The index builder's input: docs.parquet must hold the right paper under each doc id."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from rpde_pipeline import export, features
from rpde_pipeline.corpus import to_table
from rpde_pipeline.embed import EMBEDDER
from rpde_pipeline.normalize import Paper
from rpde_pipeline.vectors import AnnQuality, Ivf

PAPERS = [
    Paper(
        source="litsearch" if i % 2 else "openalex",
        openalex_id=100 + i,
        s2_corpus_id=500 + i if i % 2 else 0,
        title=f"Paper {i} über Σ-graphs",
        abstract="" if i == 2 else f"Abstract {i}",
        authors=[f"Author {a}" for a in range(i % 3)],
        author_ids=list(range(i % 3)),
        year=2015 + i,
        pub_date="2020" if i == 1 else f"20{15 + i}-01-02",
        references_oa=[100, 101, 999] if i == 6 else [],
        s2_aliases=[501, 700] if i == 3 else [],
    )
    for i in range(7)
]


def test_docs_follow_the_doc_order_across_row_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(export, "DOC_ROW_GROUP", 3)
    monkeypatch.setattr(export, "_litsearch_queries", lambda corpus, doc_of_row: [])
    corpus = to_table(PAPERS)
    edges = features.citation_edges(corpus)
    feats = features.compute(corpus, edges, 2026)
    order = np.array([4, 6, 0, 2, 5, 1, 3])
    ivf = Ivf(
        order=order,
        first_doc=np.array([0, 7], np.uint32),
        centroids_q=np.zeros((1, 8), np.int8),
        centroids_scale=np.ones(1, np.float32),
        codes=np.zeros((7, 1), np.uint8),
    )
    meta = export.export(corpus, feats, edges, ivf, AnnQuality(1, 1, 8, 1), tmp_path, EMBEDDER)

    f = pq.ParquetFile(tmp_path / "docs.parquet")
    assert [f.metadata.row_group(g).num_rows for g in range(f.num_row_groups)] == [3, 3, 1]
    for doc, (row, got) in enumerate(zip(order.tolist(), f.read().to_pylist(), strict=True)):
        p = PAPERS[row]
        assert got["doc_id"] == doc
        for name in ("source", "openalex_id", "s2_corpus_id", "title", "abstract", "authors"):
            assert got[name] == getattr(p, name)
        assert got["pub_date"] == ("" if row == 1 else p.pub_date)  # full dates only
        assert got["year"] == p.year
        assert got["n_refs_external"] == (1 if row == 6 else 0)  # 999 is not in the corpus
        assert bool(got["flags"] & 4) == (row != 2)  # has an abstract
    graph = pq.read_table(tmp_path / "graph.parquet")
    assert graph.to_pylist() == [{"src_doc": 1, "dst_doc": 2}, {"src_doc": 1, "dst_doc": 5}]
    assert meta["sources"] == {"litsearch": 3, "openalex": 4}
    assert json.loads((tmp_path / "meta.json").read_text())["n_docs"] == 7


def test_a_papers_own_s2_id_wins_over_an_alias() -> None:
    rows = export._s2_rows(to_table(PAPERS))
    assert rows == {501: 1, 503: 3, 505: 5, 700: 3}
