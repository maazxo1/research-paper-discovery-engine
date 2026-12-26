"""Hand-off to the TypeScript index builder (tools/index-builder), all in doc-id order.

out/sample/
  docs.parquet            one row per doc (snappy, readable by hyparquet without codecs)
  graph.parquet           in-corpus citations (src_doc cites dst_doc), sorted
  arrays/*.bin            little-endian raw arrays, described by arrays.json (incl. the
                          SIM lists sim_src/sim_dst/sim_score/sim_comp, by src doc then score)
  arrays.json             {name: {dtype, shape, file}}
  litsearch-queries.json  evaluation queries with gold doc ids
  meta.json               counts, dictionaries, ANN quality (gate value)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from rpde_pipeline.config import RAW_LITSEARCH
from rpde_pipeline.corpus import SCHEMA
from rpde_pipeline.embed import EmbedderSpec
from rpde_pipeline.features import FeatureTable
from rpde_pipeline.similar import SimilarPairs
from rpde_pipeline.vectors import NPROBE, NPROBE_MAX, AnnQuality, Ivf

log = logging.getLogger(__name__)

I64 = npt.NDArray[np.int64]

# The index builder streams one row group at a time, so these bound its memory.
DOC_ROW_GROUP = 8_192
EDGE_ROW_GROUP = 1_048_576


def _write_array(arrays: dict[str, Any], out: Path, name: str, a: npt.NDArray[Any]) -> None:
    a = np.ascontiguousarray(a)
    if a.dtype.byteorder == ">":
        raise ValueError("big-endian array")
    (out / "arrays").mkdir(parents=True, exist_ok=True)
    path = out / "arrays" / f"{name}.bin"
    a.tofile(path)
    arrays[name] = {"dtype": a.dtype.name, "shape": list(a.shape), "file": f"arrays/{name}.bin"}


# Corpus columns copied to docs.parquet, and the features stored next to them.
TEXT_COLUMNS = (
    "source",
    "openalex_id",
    "s2_corpus_id",
    "title",
    "abstract",
    "authors",
    "author_ids",
    "venue",
    "doi",
    "arxiv_id",
    "oa_url",
    "pub_date",
    "cited_by",
)
COLUMNS = (*TEXT_COLUMNS, "s2_aliases")
FEATURE_COLUMNS = (
    "year",
    "field",
    "subfield",
    "flags",
    "cites_log",
    "velocity",
    "citerank_p",
    "pagerank_p",
    "cite_pctl_age",
    "venue_prior",
)
DOC_SCHEMA = pa.schema(
    [
        ("doc_id", pa.int64()),
        *((c, SCHEMA.field(c).type) for c in TEXT_COLUMNS),
        ("n_refs_external", pa.int64()),
        *((c, pa.int64()) for c in FEATURE_COLUMNS),
    ]
)


def _write_docs(
    corpus: pa.Table, feats: FeatureTable, refs_external: I64, order: I64, path: Path
) -> None:
    """docs.parquet in doc-id order, one row group in memory at a time."""
    # `take` copies a chunked column whole on every call, so each column becomes one chunk;
    # abstracts can exceed the 2 GB of 32-bit string offsets, hence large_string.
    texts = corpus.select(TEXT_COLUMNS)
    at = texts.schema.get_field_index("abstract")
    texts = texts.set_column(at, "abstract", texts["abstract"].cast(pa.large_string()))
    texts = texts.combine_chunks()
    with pq.ParquetWriter(path, DOC_SCHEMA, compression="snappy") as writer:
        for start in range(0, len(order), DOC_ROW_GROUP):
            rows = order[start : start + DOC_ROW_GROUP]
            block = texts.take(pa.array(rows))
            full_date = pc.equal(pc.utf8_length(block["pub_date"]), 10)
            columns = {
                "doc_id": np.arange(start, start + len(rows)),
                **{c: block[c] for c in TEXT_COLUMNS},
                "pub_date": pc.if_else(full_date, block["pub_date"], ""),
                "n_refs_external": refs_external[rows],
                **{c: getattr(feats, c)[rows].astype(np.int64) for c in FEATURE_COLUMNS},
            }
            table = pa.table([columns[c] for c in DOC_SCHEMA.names], names=DOC_SCHEMA.names)
            writer.write_table(table.cast(DOC_SCHEMA), row_group_size=DOC_ROW_GROUP)


def export(
    corpus: pa.Table,
    feats: FeatureTable,
    edges: tuple[I64, I64],
    ivf: Ivf,
    ann: AnnQuality,
    out: Path,
    embedder: EmbedderSpec,
    similar: SimilarPairs | None = None,
) -> dict[str, Any]:
    """Writes the index builder's input. `corpus` needs COLUMNS."""
    out.mkdir(parents=True, exist_ok=True)
    n = corpus.num_rows
    doc_of_row = np.empty(n, dtype=np.int64)
    doc_of_row[ivf.order] = np.arange(n)
    src, dst = edges
    refs_external = np.maximum(0, feats.n_refs - np.bincount(src, minlength=n))
    _write_docs(corpus, feats, refs_external, ivf.order, out / "docs.parquet")

    gsrc = doc_of_row[src]
    gdst = doc_of_row[dst]
    g_order = np.lexsort((gdst, gsrc))
    pq.write_table(
        pa.table({"src_doc": gsrc[g_order], "dst_doc": gdst[g_order]}),
        out / "graph.parquet",
        compression="snappy",
        row_group_size=EDGE_ROW_GROUP,
    )

    arrays: dict[str, Any] = {}
    # Arrays of an earlier layout must not linger next to the new ones.
    for stale in (out / "arrays").glob("*.bin"):
        stale.unlink()
    _write_array(arrays, out, "centroids_q", ivf.centroids_q)
    _write_array(arrays, out, "centroids_scale", ivf.centroids_scale.astype(np.float32))
    _write_array(arrays, out, "first_doc", ivf.first_doc.astype(np.uint32))
    _write_array(arrays, out, "codes", ivf.codes)
    if similar is not None:
        s_src = doc_of_row[similar.i]
        s_dst = doc_of_row[similar.j]
        s_order = np.lexsort((-similar.score.astype(np.int64), s_src))
        _write_array(arrays, out, "sim_src", s_src[s_order].astype(np.uint32))
        _write_array(arrays, out, "sim_dst", s_dst[s_order].astype(np.uint32))
        _write_array(arrays, out, "sim_score", similar.score[s_order])
        _write_array(arrays, out, "sim_comp", similar.components[s_order])
    (out / "arrays.json").write_text(json.dumps(arrays, indent=1))

    queries = _litsearch_queries(corpus, doc_of_row)
    (out / "litsearch-queries.json").write_text(json.dumps(queries, indent=1))
    missing = sum(len(q["missing_corpusids"]) for q in queries)

    meta = {
        "n_docs": n,
        "k": len(ivf.first_doc) - 1,
        "dim": int(ivf.centroids_q.shape[1]),
        # The Worker embeds queries with exactly this model and instruction (embedder.ts).
        "model": embedder.workers_ai,
        "query_instruction": embedder.query_instruction,
        "nprobe_default": NPROBE,
        "nprobe_max": NPROBE_MAX,
        "ann": {
            "at_10_in_100": ann.at_10_in_100,
            "at_100_in_100": ann.at_100_in_100,
            "nprobe": ann.nprobe,
            "n_queries": ann.n_queries,
        },
        "fields": feats.fields,
        "subfields": feats.subfields,
        "in_corpus_edges": feats.in_corpus_edges,
        "similar": None
        if similar is None
        else {
            "pairs": len(similar.i),
            "blend": {"w_cocite_coupling_emb": list(similar.blend.w), "b": similar.blend.b},
            "heldout_test": similar.report,
        },
        "litsearch_queries": len(queries),
        "litsearch_gold_missing": missing,
        # The two sources of a full build are always listed; weekly merges add "arxiv".
        "sources": {"litsearch": 0, "openalex": 0}
        | {str(v["values"]): v["counts"] for v in corpus["source"].value_counts().to_pylist()},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("exported %d docs to %s (gold papers missing: %d)", n, out, missing)
    return meta


def _s2_rows(corpus: pa.Table) -> dict[int, int]:
    """Row of every S2 corpus id: a paper's own id wins over an alias."""
    aliases = corpus["s2_aliases"].to_pylist()
    rows = {a: i for i, ids in enumerate(aliases) for a in ids or ()}
    rows.update({s2: i for i, s2 in enumerate(corpus["s2_corpus_id"].to_pylist()) if s2})
    return rows


def _litsearch_queries(corpus: pa.Table, doc_of_row: I64) -> list[dict[str, Any]]:
    by_s2 = _s2_rows(corpus)
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT query_set, query, specificity, quality, corpusids "
        f"FROM read_parquet('{(RAW_LITSEARCH / 'queries.parquet').as_posix()}')"
    ).fetchall()
    out = []
    for qid, (qset, query, spec, quality, corpusids) in enumerate(rows):
        gold = [int(doc_of_row[by_s2[c]]) for c in corpusids if c in by_s2]
        out.append(
            {
                "qid": qid,
                "query_set": qset,
                "query": query,
                "specificity": spec,
                "quality": quality,
                "gold_doc_ids": gold,
                "missing_corpusids": [c for c in corpusids if c not in by_s2],
            }
        )
    return out
