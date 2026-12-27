"""The quality gate before a weekly deploy: production search on LitSearch must not get worse.

The reference is fixed by the last full build and passed on from week to week, so many small
losses cannot add up unnoticed. Nothing is chosen by these scores; they can only stop a deploy.
Query vectors are stored, so no model runs here.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from rpde_pipeline.embed import check_tag, tag_path
from rpde_pipeline.eval.litsearch import (
    METRICS,
    PRIMARY,
    _runner,
    query_tag,
    read_queries,
    read_run,
)

log = logging.getLogger(__name__)

ROW = "E"  # production order: learned ranker over both engines
MAX_DROP = 0.02
REFERENCE = "quality-reference.json"
VECTORS = "query-vectors.f32.npy"


def failures(now: dict[str, float], reference: dict[str, float]) -> list[str]:
    return [
        f"{name} {now[name]:.4f} is more than {MAX_DROP} below {ref:.4f}"
        for name, ref in reference.items()
        if now[name] < ref - MAX_DROP
    ]


def measure(out: Path, site: Path) -> dict[str, float]:
    """Production R@20 and nDCG@10 on LitSearch; `out/eval` must hold the query vectors."""
    ev = out / "eval"
    (ev / "runs").mkdir(parents=True, exist_ok=True)
    check_tag(ev / VECTORS, query_tag())
    (ev / "runs" / f"{ROW}.tsv").unlink(missing_ok=True)  # never score an earlier index
    _runner(out, "prepare")
    _runner(out, "run", "--site", str(site.resolve()), "--production-only")
    queries = read_queries(ev / "queries.jsonl")
    run = read_run(ev / "runs" / f"{ROW}.tsv")
    qrels = {q["qid"]: q["gold"] for q in queries}
    qids = [q["qid"] for q in queries]
    return {name: float(METRICS[name](run, qrels, qids).mean()) for name in PRIMARY}


def set_reference(out: Path, site: Path) -> dict[str, float]:
    """After a full build: later weekly indexes are held to these scores."""
    scores = measure(out, site)
    (out / REFERENCE).write_text(json.dumps(scores, indent=1) + "\n", encoding="utf-8")
    return scores


def check(base: Path, out: Path, site: Path) -> bool:
    reference = json.loads((base / REFERENCE).read_text(encoding="utf-8"))
    (out / "eval").mkdir(parents=True, exist_ok=True)
    for path in (base / "eval" / VECTORS, tag_path(base / "eval" / VECTORS)):
        shutil.copyfile(path, out / "eval" / path.name)
    now = measure(out, site)
    bad = failures(now, reference)
    log.info("quality now %s, reference %s", now, reference)
    for problem in bad:
        log.error("quality gate: %s", problem)
    if not bad:
        shutil.copyfile(base / REFERENCE, out / REFERENCE)
    return not bad
