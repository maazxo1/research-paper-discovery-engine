"""Writes the index builder's loader fixture: a 20-paper hand-off with small row groups.

uv run python tests/make_export_mini.py ../tools/index-builder/test/fixtures/export-mini
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

N = 20


def main(out: Path) -> None:
    ints = ("cited_by", "n_refs_external", "year", "field", "subfield", "flags", "cites_log")
    ints += ("velocity", "citerank_p", "pagerank_p", "cite_pctl_age", "venue_prior")
    texts = ("source", "abstract", "venue", "doi", "arxiv_id", "oa_url", "pub_date")
    rows = [
        {
            "doc_id": i,
            "openalex_id": 4_000_000_000 + i,
            "s2_corpus_id": 0,
            "title": f"Paper {i} über Σ-graphs",
            "authors": [f"Author {a}" for a in range(i % 3)],
            **{c: f"{c} {i}" for c in texts},
            **{c: i + k for k, c in enumerate(ints)},
        }
        for i in range(N)
    ]
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(rows), out / "docs.parquet", compression="snappy", row_group_size=8
    )
    src = np.repeat(np.arange(N), 2)
    pq.write_table(
        pa.table({"src_doc": src, "dst_doc": (src * 7 + np.tile([1, 2], N)) % N}),
        out / "graph.parquet",
        compression="snappy",
        row_group_size=16,
    )
    arrays = {
        "centroids_q": np.zeros((1, 8), dtype=np.int8),
        "centroids_scale": np.ones(1, dtype=np.float32),
        "first_doc": np.array([0, N], dtype=np.uint32),
        "codes": np.zeros((N, 1), dtype=np.uint8),
    }
    spec = {}
    for name, a in arrays.items():
        a.tofile(out / f"{name}.bin")
        spec[name] = {"dtype": a.dtype.name, "shape": list(a.shape), "file": f"{name}.bin"}
    (out / "arrays.json").write_text(json.dumps(spec, indent=1) + "\n", newline="\n")
    (out / "meta.json").write_text(json.dumps({"n_docs": N, "k": 1, "dim": 8}) + "\n", newline="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
