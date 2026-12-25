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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from rpde_pipeline.config import RAW_LITSEARCH
from rpde_pipeline.embed import EmbedderSpec
from rpde_pipeline.features import FeatureTable
from rpde_pipeline.normalize import Paper
from rpde_pipeline.similar import SimilarResult
from rpde_pipeline.vectors import NPROBE, NPROBE_MAX, AnnQuality, Ivf

log = logging.getLogger(__name__)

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


def export(
    papers: Sequence[Paper],
    feats: FeatureTable,
    edges: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]],
    ivf: Ivf,
    ann: AnnQuality,
    out: Path,
    embedder: EmbedderSpec,
    similar: SimilarResult | None = None,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    order = ivf.order
    doc_of_row = np.empty(len(papers), dtype=np.int64)
    doc_of_row[order] = np.arange(len(papers))
    src, dst = edges
    out_deg = np.bincount(src, minlength=len(papers))

    rows = []
    for doc, row in enumerate(order.tolist()):
        p = papers[row]
        refs_total = max(len(p.references_oa), len(p.references_s2))
        rows.append(
            {
                "doc_id": doc,
                "source": p.source,
                "openalex_id": p.openalex_id,
                "s2_corpus_id": p.s2_corpus_id,
                "title": p.title,
                "abstract": p.abstract,
                "authors": p.authors,
                "author_ids": p.author_ids,
                "venue": p.venue,
                "doi": p.doi,
                "arxiv_id": p.arxiv_id,
                "oa_url": p.oa_url,
                "pub_date": p.pub_date if len(p.pub_date) == 10 else "",
                "cited_by": p.cited_by,
                "n_refs_external": max(0, refs_total - int(out_deg[row])),
                "year": int(feats.year[row]),
                "field": int(feats.field[row]),
                "subfield": int(feats.subfield[row]),
                "flags": int(feats.flags[row]),
                "cites_log": int(feats.cites_log[row]),
                "velocity": int(feats.velocity[row]),
                "citerank_p": int(feats.citerank_p[row]),
                "pagerank_p": int(feats.pagerank_p[row]),
                "cite_pctl_age": int(feats.cite_pctl_age[row]),
                "venue_prior": int(feats.venue_prior[row]),
            }
        )
    pq.write_table(
        pa.Table.from_pylist(rows),
        out / "docs.parquet",
        compression="snappy",
        row_group_size=DOC_ROW_GROUP,
    )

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

    queries = _litsearch_queries(papers, doc_of_row)
    (out / "litsearch-queries.json").write_text(json.dumps(queries, indent=1))
    missing = sum(len(q["missing_corpusids"]) for q in queries)

    meta = {
        "n_docs": len(papers),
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
        "sources": {
            "litsearch": sum(1 for p in papers if p.source == "litsearch"),
            "openalex": sum(1 for p in papers if p.source == "openalex"),
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("exported %d docs to %s (gold papers missing: %d)", len(papers), out, missing)
    return meta


def _litsearch_queries(
    papers: Sequence[Paper], doc_of_row: npt.NDArray[np.int64]
) -> list[dict[str, Any]]:
    by_s2 = {a: i for i, p in enumerate(papers) for a in p.s2_aliases}
    by_s2.update({p.s2_corpus_id: i for i, p in enumerate(papers) if p.s2_corpus_id})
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
