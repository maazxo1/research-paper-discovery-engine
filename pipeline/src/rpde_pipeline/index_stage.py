"""Corpus + vectors → everything the index builder reads: IVF, features, similar papers, export.

A full build compares all papers for the similar-paper lists, which needs a GPU at 1M papers.
A weekly merge passes the last build's lists and only adds the new papers (ADR-041).
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import numpy as np
import pyarrow.compute as pc

from rpde_pipeline import export, features, similar, vectors
from rpde_pipeline.config import AS_OF_YEAR
from rpde_pipeline.corpus import read_columns
from rpde_pipeline.embed import EMBEDDER, check_tag, matrix_tag
from rpde_pipeline.similar_update import update_similar
from rpde_pipeline.sources import retraction_watch

log = logging.getLogger("rpde.index")


def build(out: Path, similar_from: Path | None = None) -> bool:
    """Writes the export into `out`; False when the vector index fails its quality gate."""
    vectors_path = out / "vectors.f16.npy"
    # The manifest will name EMBEDDER as the model of these vectors: prove it.
    check_tag(vectors_path, matrix_tag(EMBEDDER.hf_name, EMBEDDER.dim, None))
    x = np.load(vectors_path, mmap_mode="r")  # float16; every step reads it in blocks
    # Each step loads only its own corpus columns, so texts and vectors are never in memory
    # together (ADR-038).
    corpus = read_columns(out / "corpus.parquet", (*features.COLUMNS, "doi"))
    if retraction_watch.PATH.exists():
        corpus = retraction_watch.mark(
            corpus, retraction_watch.retracted_dois(retraction_watch.PATH)
        )
    else:
        log.warning("no Retraction Watch list (`rpde retractions`): using OpenAlex's flags only")
    log.info("retracted papers: %d", pc.sum(corpus["is_retracted"]).as_py())
    n = corpus.num_rows
    if x.shape[0] != n:
        raise SystemExit(f"vectors ({x.shape[0]}) do not match corpus ({n})")
    edges = features.citation_edges(corpus)
    as_of = AS_OF_YEAR if similar_from is None else max(AS_OF_YEAR, dt.date.today().year)
    feats = features.compute(corpus, edges, as_of)
    del corpus
    log.info("features done")
    ivf = vectors.build_ivf(x, feats.year)
    ann = vectors.ann_quality(ivf, x)
    log.info(
        "IVF quality (nprobe %d): 10@100 %.4f, 100@100 %.4f",
        ann.nprobe,
        ann.at_10_in_100,
        ann.at_100_in_100,
    )
    if similar_from is None:
        sim = similar.compute_similar(n, *edges, x)
    else:
        last = similar.SimilarPairs.load(similar_from)
        sim = update_similar(last, *edges, x, last.n)
        del last
    sim.save(out / "similar.npz")  # weekly updates start from it
    log.info("similar papers done")
    corpus = read_columns(out / "corpus.parquet", export.COLUMNS)
    meta = export.export(corpus, feats, edges, ivf, ann, out, EMBEDDER, sim)
    log.info("%d docs exported", meta["n_docs"])
    if ann.at_10_in_100 < vectors.MIN_ANN_10_AT_100:
        log.error(
            "ANN gate failed: 10@100 %.4f < %.2f (doc 04 §8)",
            ann.at_10_in_100,
            vectors.MIN_ANN_10_AT_100,
        )
        return False
    return True
