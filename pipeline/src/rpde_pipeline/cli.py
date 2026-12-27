"""Command-line entry point: `uv run rpde <command>`.

rpde version
rpde retractions                        current Retraction Watch list, used by every `index` step
rpde sample corpus [--max-requests N]   LitSearch + OpenAlex → out/sample/corpus.parquet
rpde sample embed                       the embedder on the local GPU → out/sample/vectors.f16.npy
rpde sample index                       IVF, recall gate, graph features, export
rpde full plan                          stratified ~1M cut from OpenAlex counts → out/full/plan.json
rpde full fetch [--max-requests N]      fetch the selected strata (resumable, daily budget)
rpde full corpus                        sample + fetched strata, deduplicated → corpus.parquet
rpde full embed | index                 as for the sample, on the full corpus
rpde {sample,full} citctx               citation-context queries from unarXive (LTR data)
rpde {sample,full} ltr data [--site d]  LTR features with the production extractor (GPU + Node)
rpde {sample,full} ltr train            LightGBM on CitCtx; test report; model + parity export
rpde {sample,full} judge queries        the 200 judged queries (never LitSearch)
rpde {sample,full} judge pool --site d  pooled top 30 of lexical, dense, RRF, LTR (GPU + Node)
rpde {sample,full} judge run [--model]  UMBRELA judgements on local Ollama models (resumable)
rpde {sample,full} judge audit          300 balanced pairs for the human audit (label-ui)
rpde {sample,full} judge report         judge-vs-judge and judge-vs-human agreement (kappa)
rpde {sample,full} behaviour --site d   title and author lookups (doc 15 step 6)
rpde {sample,full} judge gen sources|run|assemble|pool|filter|judge
                                        generated training queries (doc 15)
rpde full judge known sources|graded    known-paper and graded queries for the 1M index
rpde full boost dump|pool|tune|gate     the citation boost's strength (ADR-047)
rpde {sample,full} judge calibrate prepare|run|report
                                        judges vs expert grades (CSFCube, TREC-COVID)
rpde eval litsearch [--profile full]    LitSearch ablation rows → docs/results (doc 08 §4)
rpde weekly merge --base d --out d      new papers from D1 + the live corpus (ADR-042)
rpde weekly index --base d --out d      vectors, features, similar papers, export (CPU)
rpde weekly reference|check --out d --site s  LitSearch scores to hold; the deploy gate
rpde weekly purge --out d --index-version N --site-url URL
                                        remove the merged papers from D1 after the deploy
rpde weekly intake --out d              queue recent journal papers in D1 (OpenAlex)
rpde eval bakeoff                       embedder bake-off, exact dense (doc 08 §5, ADR-009)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rpde", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="print the pipeline version")
    sub.add_parser("retractions", help="download the current Retraction Watch list")
    sample = sub.add_parser("sample", help="build the ~100k-paper sample (Phase 1)")
    stages = sample.add_subparsers(dest="stage", required=True)
    corpus = stages.add_parser("corpus", help="download and assemble the corpus")
    corpus.add_argument(
        "--max-requests", type=int, default=2_500, help="OpenAlex request budget for this run"
    )
    stages.add_parser("embed", help="embed the corpus on the local GPU (resumable)")
    stages.add_parser("index", help="vectors, features and export for the index builder")
    stages.add_parser("citctx", help="citation-context queries (unarXive) for LTR")
    _behaviour_parser(stages)
    _ltr_parser(stages)
    _rerank_parser(stages)
    _judge_parser(stages)
    full = sub.add_parser("full", help="build the ~1M-paper corpus (Phase 3)")
    fstages = full.add_subparsers(dest="stage", required=True)
    fplan = fstages.add_parser("plan", help="stratified cut from OpenAlex group_by counts")
    fplan.add_argument("--target", type=int, default=1_000_000, help="new papers to select")
    ffetch = fstages.add_parser("fetch", help="fetch the planned strata (resumable)")
    ffetch.add_argument(
        "--max-requests", type=int, default=9_500, help="OpenAlex requests for this run"
    )
    fstages.add_parser("corpus", help="merge the sample and fetched strata, deduplicate")
    fstages.add_parser("embed", help="embed the full corpus on the local GPU (resumable)")
    fstages.add_parser("index", help="vectors, features and export for the index builder")
    fstages.add_parser("citctx", help="citation-context queries (unarXive) for LTR")
    _behaviour_parser(fstages)
    _ltr_parser(fstages)
    _rerank_parser(fstages)
    _deep_parser(fstages)
    _judge_parser(fstages)
    _boost_parser(fstages)
    ev = sub.add_parser("eval", help="retrieval evaluation (Phase 2)")
    ev_sets = ev.add_subparsers(dest="set", required=True)
    curve = ev_sets.add_parser("ivf-curve", help="vector-index recall against bytes read")
    curve.add_argument("--profile", choices=("sample", "full"), default="full")
    lit = ev_sets.add_parser("litsearch", help="LitSearch ablation on a built index")
    lit.add_argument(
        "--skip-embed", action="store_true", help="reuse eval/query-vectors.f32.npy if present"
    )
    lit.add_argument(
        "--report-only",
        action="store_true",
        help="recompute metrics from existing runs (no TypeScript runner)",
    )
    lit.add_argument("--profile", choices=("sample", "full"), default="sample")
    lit.add_argument("--site", type=Path, help="built index to evaluate (default: <profile>/site)")
    ev_sets.add_parser("bakeoff", help="embedder bake-off on the sample (GPU, resumable)")
    _weekly_parser(sub)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if args.command == "eval" and args.set == "litsearch":
        from rpde_pipeline.config import profile_dir
        from rpde_pipeline.eval.litsearch import litsearch as run_litsearch

        path = run_litsearch(
            skip_embed=args.skip_embed or args.report_only,
            skip_runner=args.report_only,
            site=args.site,
            corpus=profile_dir(args.profile),
        )
        print(f"report -> {path}")
        return 0
    if args.command == "eval" and args.set == "ivf-curve":
        from rpde_pipeline.config import REPO, profile_dir
        from rpde_pipeline.eval import ivf_curve

        dest = REPO / "docs" / "results" / "ivf-recall.json"
        for row in ivf_curve.run(profile_dir(args.profile), dest)["rows"]:
            print(row)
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
    elif args.command == "full" and args.stage in ("plan", "fetch", "corpus"):
        return _full(args)
    elif args.command in ("sample", "full") and args.stage == "embed":
        from rpde_pipeline.config import profile_dir
        from rpde_pipeline.corpus import read_corpus
        from rpde_pipeline.embed import embed_texts

        out = profile_dir(args.command)
        papers = read_corpus(out / "corpus.parquet")
        print(embed_texts([p.embed_text for p in papers], out))
    elif args.command in ("sample", "full") and args.stage == "citctx":
        from rpde_pipeline import citctx
        from rpde_pipeline.config import profile_dir

        print(citctx.build(profile_dir(args.command)))
    elif args.command in ("sample", "full") and args.stage == "behaviour":
        from rpde_pipeline.config import profile_dir
        from rpde_pipeline.eval import behaviour

        out = profile_dir(args.command)
        print(behaviour.run(out, args.site or out / "site"))
    elif args.command in ("sample", "full") and args.stage == "ltr":
        return _ltr(args)
    elif args.command == "full" and args.stage == "boost":
        return _boost(args)
    elif args.command in ("sample", "full") and args.stage == "judge":
        return _judge(args)
    elif args.command == "full" and args.stage == "deep":
        return _deep(args)
    elif args.command in ("sample", "full") and args.stage == "rerank":
        return _rerank(args)
    elif args.command in ("sample", "full") and args.stage == "index":
        from rpde_pipeline.config import profile_dir
        from rpde_pipeline.index_stage import build

        return 0 if build(profile_dir(args.command)) else 1
    elif args.command == "retractions":
        from rpde_pipeline.sources import retraction_watch

        print(retraction_watch.download(), "retracted DOIs")
    elif args.command == "weekly":
        return _weekly(args)
    return 0


def _behaviour_parser(stages: Any) -> None:
    b = stages.add_parser(
        "behaviour", help="title and author lookups on a built index (GPU + Node)"
    )
    b.add_argument("--site", type=Path, help="built index (default: <profile>/site)")


def _rerank_parser(stages: Any) -> None:
    rr = stages.add_parser("rerank", help="cross-encoder pass: tune, gate, LitSearch rows (GPU)")
    rr.add_argument("rerank_step", choices=("parity", "tune", "litsearch"))
    rr.add_argument("--site", type=Path, help="built index (default: <profile>/site)")
    rr.add_argument("--url", default="http://127.0.0.1:8797", help="tools/spike-ai dev (parity)")


def _rerank(args: argparse.Namespace) -> int:
    from rpde_pipeline.config import profile_dir
    from rpde_pipeline.eval import rerank, rerank_parity

    out = profile_dir(args.command)
    site = args.site or out / "site"
    if args.rerank_step == "parity":
        dest = out / "rerank" / "parity.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        p = rerank_parity.run(out, args.url, dest)
        print(p)
        return 0 if p.passed else 1
    if args.rerank_step == "tune":
        print(json.dumps(rerank.tune(out, site), indent=1))
    else:
        print(rerank.litsearch_rows(out, site))
    return 0


def _deep_parser(stages: Any) -> None:
    d = stages.add_parser("deep", help="Deep Search and Ask evaluation (ADR-058, ADR-059)")
    steps = d.add_subparsers(dest="deep_step", required=True)
    steps.add_parser("questions", help="write the fixed question sets")
    j = steps.add_parser("judge", help="grade the papers no one has graded yet (local Ollama)")
    j.add_argument("set", choices=("dev", "test"))
    steps.add_parser("tune", help="score the settings on the development questions")
    steps.add_parser("gate", help="the ship gate on the held-out questions, once")
    steps.add_parser("litsearch", help="LitSearch rows, once")
    steps.add_parser("checker-pairs", help="SciFact pairs for Ask's checker")
    steps.add_parser("checker", help="the checker's threshold and gate")


def _deep(args: argparse.Namespace) -> int:
    from rpde_pipeline.config import RAW_SCIFACT, profile_dir
    from rpde_pipeline.eval import deep

    out = profile_dir(args.command)
    step = args.deep_step
    if step == "judge":
        print(deep.judge_new(out, args.set), "graded")
        return 0
    if step == "checker-pairs":
        print(deep.checker_pairs(RAW_SCIFACT, out))
        return 0
    run = {
        "questions": deep.make_questions,
        "tune": deep.tune,
        "gate": deep.gate,
        "litsearch": deep.litsearch,
        "checker": deep.checker,
    }[step]
    print(json.dumps(run(out), indent=1))
    return 0


def _ltr_parser(stages: Any) -> None:
    ltr = stages.add_parser("ltr", help="learning-to-rank data and training")
    steps = ltr.add_subparsers(dest="ltr_step", required=True)
    data = steps.add_parser("data", help="features via the production extractor (Node + GPU)")
    data.add_argument("--site", type=Path, help="built index (default: <profile>/site)")
    tr = steps.add_parser("train", help="train, report on CitCtx-test, export model + parity")
    tr.add_argument("--no-ablation", action="store_true", help="skip drop-group retraining")
    jd = steps.add_parser("judged-data", help="judged generated queries → features (doc 15)")
    jd.add_argument("--site", type=Path, help="built index (default: <profile>/site)")
    jd.add_argument("--rule", help="judge rule, overriding the calibration's choice")
    steps.add_parser("judged-train", help="train on judged labels; ship gate on judged-test")
    fd = steps.add_parser("full-data", help="features of the full index's query sets (ADR-047)")
    fd.add_argument("--site", type=Path, help="built index (default: <profile>/site)")
    steps.add_parser("full-fit", help="train the candidates and pool their top papers")
    steps.add_parser("full-tune", help="choose the model and boost on the tuning sets")
    steps.add_parser("full-gate", help="the ship gate on the held-out sets, once")
    for name in ("sources", "generate", "data", "gate"):
        steps.add_parser(f"confirm-{name}", help="the last ranking test (ltr/confirm.py)")


def _boost_parser(stages: Any) -> None:
    b = stages.add_parser("boost", help="choose and gate the citation boost (ADR-047)")
    b.add_argument("boost_step", choices=("dump", "pool", "tune", "gate", "pages", "sets"))
    b.add_argument("--site", type=Path, help="built index (dump, pages; default the profile's)")
    b.add_argument("--beta", type=float, help="strength to gate (gate)")
    b.add_argument("--signal", choices=("cites",), default="cites")
    b.add_argument("--ratio", default="1", help="surname ratio to gate (gate)")


def _boost(args: argparse.Namespace) -> int:
    from rpde_pipeline.config import profile_dir
    from rpde_pipeline.eval import boost

    out = profile_dir(args.command)
    if args.boost_step == "dump":
        boost.dump(out, args.site or out / "site")
    elif args.boost_step == "pool":
        print(boost.write_pool(out), "pairs")
    elif args.boost_step == "tune":
        print(json.dumps(boost.tune(out)["chosen"], indent=1))
    elif args.boost_step == "pages":
        print(boost.add_pages(out, args.site or out / "site"), "new pairs to grade")
    elif args.boost_step == "sets":
        boost.rerank_sets(out)
    else:
        if args.beta is None:
            raise SystemExit("boost gate needs --beta")
        print(json.dumps(boost.gate(out, boost.Setting(args.beta, args.signal, args.ratio))))
    return 0


def _judge_parser(stages: Any) -> None:
    judge = stages.add_parser("judge", help="LLM relevance judgements and the human audit")
    steps = judge.add_subparsers(dest="judge_step", required=True)
    steps.add_parser("queries", help="build the 200 judged queries")
    pool = steps.add_parser("pool", help="pool the systems' top 30 (Node + GPU)")
    pool.add_argument("--site", type=Path, required=True, help="built index to pool from")
    jr = steps.add_parser("run", help="judge every pooled pair (local Ollama)")
    jr.add_argument("--model", action="append", help="Ollama model (default: both judges)")
    steps.add_parser("audit", help="sample the human audit pairs")
    steps.add_parser("report", help="agreement between judges and with the human labels")
    gen = steps.add_parser("gen", help="generated training queries (doc 15 §3)")
    gen.add_argument("gen_step", choices=("sources", "run", "assemble", "pool", "filter", "judge"))
    gen.add_argument("--model", action="append", help="Ollama judge (judge step; default both)")
    gen.add_argument("--site", type=Path, help="built index to pool from (pool step)")
    gen.add_argument("--depth", type=int, default=20, help="pool depth per system")
    known = steps.add_parser("known", help="test queries for the full index (ADR-047)")
    known.add_argument("known_step", choices=("sources", "graded"))
    cal = steps.add_parser("calibrate", help="judges vs expert grades (CSFCube, TREC-COVID)")
    cal.add_argument("calibrate_step", choices=("prepare", "run", "report"))
    cal.add_argument("--model", action="append", help="Ollama model (default: both judges)")


def _judge(args: argparse.Namespace) -> int:
    from rpde_pipeline.config import profile_dir
    from rpde_pipeline.judge import run
    from rpde_pipeline.judge.ollama import JUDGES

    out = profile_dir(args.command)
    if args.judge_step == "queries":
        print(run.make_queries(out))
    elif args.judge_step == "pool":
        print(run.make_pool(out, args.site))
    elif args.judge_step == "run":
        for m in args.model or JUDGES:
            print(m, run.judge(out, m), "judged")
    elif args.judge_step == "audit":
        a, b = (run.grades(out, m) for m in JUDGES)
        print(run.write_audit(out, run.audit_sample(a, b)))
    elif args.judge_step == "report":
        print(json.dumps(run.report(out), indent=1))
    elif args.judge_step == "gen":
        return _gen(args, out)
    elif args.judge_step == "known":
        from rpde_pipeline.config import profile_dir as dir_of
        from rpde_pipeline.judge import known

        sample = dir_of("sample")
        if out == sample:
            raise SystemExit("judge known builds on the sample's queries: use `rpde full`")
        if args.known_step == "sources":
            print(known.make_sources(out, sample))
        else:
            print(json.dumps(known.graded(out, sample, JUDGES[0])))
    elif args.judge_step == "calibrate":
        from rpde_pipeline.config import RAW_CALIBRATION
        from rpde_pipeline.judge import calibrate

        if args.calibrate_step == "prepare":
            print(calibrate.prepare(out, RAW_CALIBRATION))
        elif args.calibrate_step == "run":
            for m in args.model or JUDGES:
                print(m, calibrate.run(out, m), "graded")
        else:
            print(json.dumps(calibrate.report(out), indent=1))
    return 0


def _gen(args: argparse.Namespace, out: Path) -> int:
    from rpde_pipeline.judge import generate as g
    from rpde_pipeline.judge import run

    if args.gen_step == "sources":
        src = g.pick_sources(out / "docs.parquet", g.excluded_docs(out))
        print(g.write_sources(src, g.sources_path(out)), len(src))
    elif args.gen_step == "run":
        ask, client = g.ollama_client()
        try:
            print(g.generate(out, g.read_sources(g.sources_path(out)), ask), "generated")
        finally:
            client.close()
    elif args.gen_step == "assemble":
        qs = g.assemble(out, g.read_sources(g.sources_path(out)))
        print(g.write_queries(qs, out / "gen" / "queries.jsonl"), len(qs))
    elif args.gen_step == "pool":
        if args.site is None:
            raise SystemExit("judge gen pool needs --site")
        print(run.make_pool(out, args.site, "gen", args.depth))
    elif args.gen_step == "filter":
        print(json.dumps(g.consistent(out), indent=1))
    else:
        from rpde_pipeline.judge.ollama import JUDGES

        for m in args.model or JUDGES:
            print(m, run.judge(out, m, query_set="gen", queries_file="queries.kept.jsonl"))
    return 0


def _ltr(args: argparse.Namespace) -> int:
    from rpde_pipeline.config import profile_dir

    out = profile_dir(args.command)
    if args.ltr_step == "data":
        from rpde_pipeline.ltr import data

        print(data.build(out, args.site or out / "site"))
        return 0
    if args.ltr_step in ("judged-data", "judged-train"):
        from rpde_pipeline.ltr import judged

        if args.ltr_step == "judged-data":
            print(judged.build(out, args.site or out / "site", args.rule))
        else:
            r = judged.train_and_gate(out)
            print(json.dumps({"test_ndcg10": r["test_ndcg10"], "gate": r["gate"]}, indent=1))
        return 0
    if args.ltr_step.startswith("confirm-"):
        from rpde_pipeline.ltr import confirm

        if args.ltr_step == "confirm-sources":
            print(confirm.make_sources(out, profile_dir("sample")), "sources")
        elif args.ltr_step == "confirm-generate":
            print(confirm.make_queries(out), "searches")
        elif args.ltr_step == "confirm-data":
            confirm.make_data(out, out / "site")
        else:
            print(json.dumps(confirm.gate(out), indent=1))
        return 0
    if args.ltr_step.startswith("full-"):
        from rpde_pipeline.ltr import full

        if args.ltr_step == "full-data":
            full.dump(out, args.site or out / "site")
        elif args.ltr_step == "full-fit":
            print(full.fit_all(out), "new pairs to grade")
        elif args.ltr_step == "full-tune":
            print(json.dumps(full.tune(out)["chosen"], indent=1))
        else:
            print(json.dumps(full.gate(out), indent=1))
        return 0
    from rpde_pipeline.ltr import run

    report = run.train_and_export(out, ablate=not args.no_ablation)
    print(json.dumps(report["test_ndcg10"]), report["model_version"])
    return 0


def _full(args: argparse.Namespace) -> int:
    from rpde_pipeline import corpus as corpus_mod
    from rpde_pipeline import selection
    from rpde_pipeline.config import FULL
    from rpde_pipeline.sources.openalex import OpenAlexClient

    plan_path = FULL / "plan.json"
    if args.stage == "corpus":
        print(corpus_mod.build_full(FULL))
        return 0
    client = OpenAlexClient(max_requests=getattr(args, "max_requests", 200))
    try:
        if args.stage == "plan":
            plan = selection.plan_quotas(selection.fetch_strata(client), args.target)
            selection.write_plan(plan, plan_path)
            for era in selection.ERAS:
                quota = sum(q for e, _s, q in plan if e == era)
                pool = sum(s.pool for e, s, _q in plan if e == era)
                print(f"{era.name}: {quota:,} of {pool:,} candidates")
            print(f"{len(plan)} strata -> {plan_path}")
            return 0
        result = selection.fetch_selected(
            client,
            selection.read_plan(plan_path),
            FULL / "parts",
            corpus_mod.write_corpus,
            valid=corpus_mod.readable_parquet,
        )
        print(
            f"strata done {result.done}, pending {result.pending}; {result.papers:,} papers this"
            f" run; {client.requests_made} requests ({client.cache_hits} cached)"
        )
        return 2 if result.budget_exhausted else 0
    finally:
        client.close()


def _weekly_parser(sub: Any) -> None:
    weekly = sub.add_parser(
        "weekly", help="merge the new papers in D1 into the index (doc 05 §8.2)"
    )
    steps = weekly.add_subparsers(dest="step", required=True)
    merge = steps.add_parser("merge", help="new papers + the live corpus → a new corpus")
    merge.add_argument("--base", type=Path, required=True, help="pipeline output of the live index")
    merge.add_argument("--no-enrich", action="store_true", help="skip OpenAlex metadata")
    index = steps.add_parser("index", help="vectors, features and export of the new corpus (CPU)")
    index.add_argument("--base", type=Path, required=True, help="pipeline output of the live index")
    ref = steps.add_parser("reference", help="after a full build: fix the scores to hold")
    check = steps.add_parser("check", help="quality gate: the new index against the reference")
    check.add_argument("--base", type=Path, required=True, help="pipeline output of the live index")
    for step in (ref, check):
        step.add_argument("--site", type=Path, required=True, help="the built index")
    purge = steps.add_parser("purge", help="remove merged papers from D1, once the index is live")
    purge.add_argument("--index-version", type=int, required=True, help="the version now live")
    where = purge.add_mutually_exclusive_group(required=True)
    where.add_argument("--site-url", help="the live site, which must serve that version")
    where.add_argument("--local", type=Path, help="local D1 state directory (rehearsal)")
    intake = steps.add_parser("intake", help="queue recent journal papers for the next merge")
    for step in (merge, index, ref, check, purge, intake):
        step.add_argument("--out", type=Path, required=True, help="directory of the new corpus")
    for step in (merge, intake):
        step.add_argument("--local", type=Path, help="local D1 state directory (rehearsal)")


def _weekly(args: argparse.Namespace) -> int:
    from rpde_pipeline.weekly import run

    if args.step == "merge":
        print(json.dumps(run.merge(args.base, args.out, args.local, enrich=not args.no_enrich)))
        return 0
    if args.step == "index":
        from rpde_pipeline.index_stage import build

        return 0 if build(args.out, similar_from=args.base / "similar.npz") else 1
    if args.step in ("reference", "check"):
        from rpde_pipeline.weekly import gate

        if args.step == "reference":
            print(json.dumps(gate.set_reference(args.out, args.site)))
            return 0
        return 0 if gate.check(args.base, args.out, args.site) else 1
    if args.step == "intake":
        print(json.dumps(run.intake(args.out, args.local)))
        return 0
    live = run.live_index(args.site_url) if args.site_url else None
    print(json.dumps(run.purge(args.out, args.index_version, live, args.local)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
