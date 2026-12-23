"""Command-line entry point: `uv run rpde <command>`.

rpde version
rpde sample corpus [--max-requests N]   LitSearch + OpenAlex → out/sample/corpus.parquet
rpde sample embed                       the embedder on the local GPU → out/sample/vectors.f16.npy
rpde sample index                       IVF, recall gate, graph features, export
rpde eval litsearch [--skip-embed]      LitSearch ablation rows → docs/results (doc 08 §4)
rpde eval bakeoff                       embedder bake-off, exact dense (doc 08 §5, ADR-009)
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
    ev = sub.add_parser("eval", help="retrieval evaluation (Phase 2)")
    ev_sets = ev.add_subparsers(dest="set", required=True)
    lit = ev_sets.add_parser("litsearch", help="LitSearch ablation on the sample index")
    lit.add_argument(
        "--skip-embed", action="store_true", help="reuse eval/query-vectors.f32.npy if present"
    )
    lit.add_argument(
        "--report-only",
        action="store_true",
        help="recompute metrics from existing runs (no TypeScript runner)",
    )
    ev_sets.add_parser("bakeoff", help="embedder bake-off on the sample (GPU, resumable)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if args.command == "eval" and args.set == "litsearch":
        from rpde_pipeline.eval.litsearch import litsearch as run_litsearch

        path = run_litsearch(
            skip_embed=args.skip_embed or args.report_only, skip_runner=args.report_only
        )
        print(f"report -> {path}")
        return 0
    if args.command == "eval" and args.set == "bakeoff":
        from rpde_pipeline.eval.bakeoff import bakeoff

        print(f"report -> {bakeoff()}")
        return 0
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
    from rpde_pipeline.embed import EMBEDDER, check_tag, matrix_tag

    log = logging.getLogger("rpde.index")
    papers = read_corpus(SAMPLE / "corpus.parquet")
    vectors_path = SAMPLE / "vectors.f16.npy"
    # The manifest will name EMBEDDER as the model of these vectors: prove it.
    check_tag(vectors_path, matrix_tag(EMBEDDER.hf_name, EMBEDDER.dim, None))
    x = np.load(vectors_path).astype(np.float32)
    if x.shape[0] != len(papers):
        raise SystemExit(f"vectors ({x.shape[0]}) do not match corpus ({len(papers)})")
    feats = features.compute(papers, AS_OF_YEAR)
    ivf = vectors.build_ivf(x, feats.year.astype(np.int64))
    ann = vectors.ann_quality(ivf, x)
    log.info(
        "IVF quality (nprobe %d): 10@100 %.4f, 100@100 %.4f",
        ann.nprobe,
        ann.at_10_in_100,
        ann.at_100_in_100,
    )
    meta = export.export(papers, feats, features.citation_edges(papers), ivf, ann, SAMPLE, EMBEDDER)
    if ann.at_10_in_100 < vectors.MIN_ANN_10_AT_100:
        log.error(
            "ANN gate failed: 10@100 %.4f < %.2f (doc 04 §8)",
            ann.at_10_in_100,
            vectors.MIN_ANN_10_AT_100,
        )
        return 1
    print(meta["n_docs"], "docs exported")
    return 0


if __name__ == "__main__":
    sys.exit(main())
