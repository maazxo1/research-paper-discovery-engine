from __future__ import annotations

from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rpde_pipeline.eval import behaviour


def test_cases_use_unique_titles_and_author_topic_queries(tmp_path: Path) -> None:
    n = 60
    titles = [f"Sparse attention models for long document number{i} retrieval" for i in range(n)]
    titles[0] = titles[1] = "Duplicate title for two different papers here"
    pq.write_table(
        pa.table(
            {
                "doc_id": list(range(n)),
                "title": titles,
                "abstract": ["Some abstract text."] * n,
                "authors": [[f"Grace Hopper{chr(97 + i % 26)}"] for i in range(n)],
            }
        ),
        tmp_path / "docs.parquet",
    )
    cs = behaviour.cases(tmp_path / "docs.parquet", per_kind=10)
    kinds = Counter(c["kind"] for c in cs)
    assert kinds["title"] == 10
    assert all(c["expect"] not in (0, 1) for c in cs if c["kind"] == "title")
    assert len({c["qid"] for c in cs}) == len(cs)
    assert all(c["query"].startswith("Hopper") for c in cs if c["kind"] == "author")
    assert cs == behaviour.cases(tmp_path / "docs.parquet", per_kind=10)
