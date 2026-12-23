"""Command-line entry point: `uv run rpde <command>`.

rpde version
rpde sample corpus [--max-requests N]   LitSearch + OpenAlex → out/sample/corpus.parquet
rpde sample embed                       bge-m3 on the local GPU → out/sample/vectors.f16.npy
rpde sample index                       PCA, IVF, recall gate, graph features, export
"""

from __future__ import annotations

import argparse
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rpde", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="print the pipeline version")
    sample = sub.add_parser("sample", help="build the ~100k-paper sample (Phase 1)")
    stages = sample.add_subparsers(dest="stage", required=True)
    corpus = stages.add_parser("corpus", help="download and assemble the corpus")
    corpus.add_argument(
        "--max-requests", type=int, default=2_500, help="OpenAlex request budget for this run"
    )
    stages.add_parser("embed", help="embed the corpus on the local GPU (resumable)")
    stages.add_parser("index", help="vectors, features and export for the index builder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if args.command == "version":
        from importlib.metadata import version

        print(version("rpde-pipeline"))
    elif args.command == "sample" and args.stage == "corpus":
        from rpde_pipeline import corpus as corpus_mod
        from rpde_pipeline.sources import litsearch
        from rpde_pipeline.sources.openalex import OpenAlexClient

        litsearch.download()
        client = OpenAlexClient(max_requests=args.max_requests)
        try:
            print(corpus_mod.build(client))
        finally:
            client.close()
    elif args.command == "sample" and args.stage == "embed":
        from rpde_pipeline.config import SAMPLE
        from rpde_pipeline.corpus import read_corpus
        from rpde_pipeline.embed import embed_texts

        papers = read_corpus(SAMPLE / "corpus.parquet")
        print(embed_texts([p.embed_text for p in papers], SAMPLE))
    elif args.command == "sample" and args.stage == "index":
        return _index()
    return 0


def _index() -> int:
    import numpy as np

    from rpde_pipeline import export, features, vectors
    from rpde_pipeline.config import SAMPLE
    from rpde_pipeline.corpus import AS_OF_YEAR, read_corpus
    from rpde_pipeline.embed import MODEL

    log = logging.getLogger("rpde.index")
    papers = read_corpus(SAMPLE / "corpus.parquet")
    x = np.load(SAMPLE / "vectors.f16.npy").astype(np.float32)
    if x.shape[0] != len(papers):
        raise SystemExit(f"vectors ({x.shape[0]}) do not match corpus ({len(papers)})")
    feats = features.compute(papers, AS_OF_YEAR)
    pca = vectors.fit_pca(x)
    ivf = vectors.build_ivf(x, pca, feats.year.astype(np.int64))
    recall = vectors.recall_at_100(ivf, pca, x)
    log.info("IVF Recall@100 (nprobe %d): %.4f", vectors.NPROBE, recall)
    meta = export.export(
        papers, feats, features.citation_edges(papers), pca, ivf, recall, SAMPLE, MODEL
    )
    if recall < 0.93:
        log.error("recall gate failed: %.4f < 0.93 (doc 04 §8)", recall)
        return 1
    print(meta["n_docs"], "docs exported")
    return 0


if __name__ == "__main__":
    sys.exit(main())
