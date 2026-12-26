"""The last ranking test (ADR-047): the retrained ranker without the citation boost, on
known-paper searches nobody has used.

`rpde full ltr confirm-sources`, `confirm-generate` (Ollama), `confirm-data` (GPU, Ollama's
model unloaded), `confirm-gate` once.

Two gates failed and used the first confirming searches twice, so this one draws new source
papers. The setting is fixed here, before the searches exist; the checks are `boost.verdict`,
unchanged. More searches than before (600 cited sources, 200 for each of the two least-cited
levels), because the first gate could only confirm a gain of about 5 points. The graded test
queries are the same as before: their quality checks only guard against a loss.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.eval import boost
from rpde_pipeline.judge import generate, known
from rpde_pipeline.judge.jsonlog import read_log
from rpde_pipeline.ltr import full, train
from rpde_pipeline.ltr.run import hidden

log = logging.getLogger(__name__)

MODEL = "graded + known 0.5"
SETTING = boost.Setting(0.0, "cites", full.RATIO)
N_CITED = 600
PER_LEVEL = 200
SEED = 20261227
SET = "known-final"


def base_dir(out: Path) -> Path:
    """A `gen/` layout of its own, so the first searches and their results stay as they are."""
    return out / "confirm"


def make_sources(out: Path, sample: Path) -> int:
    base, docs = base_dir(out), out / "docs.parquet"
    used = {int(r["doc"]) for r in read_log(generate.sources_path(out))}
    excluded = (
        used
        | generate.excluded_docs(out)
        | known.earlier_sources(sample, known.doc_map(sample / "docs.parquet", docs))
    )
    titles = known.canary_titles(known.CANARY.read_text(encoding="utf-8"))
    src = known.pick(docs, excluded, titles, PER_LEVEL, N_CITED, SEED)
    src = [s for s in src if s.bucket in (known.CITED, *boost.LOW_LEVELS)]
    generate.write_sources(src, generate.sources_path(base))
    if not (base / "docs.parquet").exists():
        os.link(docs, base / "docs.parquet")  # `assemble` reads the vocabulary from it
    return len(src)


def make_queries(out: Path) -> int:
    base = base_dir(out)
    src = generate.read_sources(generate.sources_path(base))
    ask, client = generate.ollama_client()
    try:
        generate.generate(base, src, ask)
    finally:
        client.close()
    qs = generate.assemble(base, src)
    generate.write_queries(qs, base / "gen" / "queries.jsonl")
    return len(qs)


def make_data(out: Path, site: Path) -> None:
    """Today's order for the new searches (`boost`), and the features the new ranker scores."""
    from concurrent.futures import ThreadPoolExecutor

    from rpde_pipeline.ltr.data import embed, runner

    base, gen = base_dir(out), base_dir(out) / "gen"
    runner("prepare", "--in", str(base.resolve()), "--set", "gen", script="pool")
    embed(gen / "queries.parsed.jsonl", gen / "qvec.f4.npy")
    rows = list(read_log(gen / "queries.parsed.jsonl"))
    boost.write_set(out / "ltr", SET, rows, [{boost.source_of(r): 3} for r in rows])
    np.save(out / "ltr" / f"{SET}.qvec.f4.npy", np.load(gen / "qvec.f4.npy"))
    at = ("--site", str(site.resolve()))
    today = ("--in", str(base.resolve()), *at, "--set", "gen", "--ratio", "1")
    new = ("dump", "--in", str(out.resolve()), *at, "--split", SET)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(runner, *today, script="boost"), pool.submit(runner, *new)]
        for j in jobs:
            j.result()


def gate(out: Path) -> dict[str, Any]:
    dest = out / "ltr" / "confirm-gate.json"
    if dest.exists():
        raise RuntimeError(f"{dest} exists: these searches confirm one ranker, once")
    base = base_dir(out)
    features, _ = train.feature_spec()

    def scored(split: train.Split) -> dict[int, boost.Candidates]:
        return full.candidates_of(split, full.model_scores(out, MODEL, split), features)

    def load(name: str) -> train.Split:
        return hidden(train.load_split(out / "ltr", name, features), features, full.NOT_SERVED)

    kq = boost.known_all(base)
    report = {
        "setting": {"model": MODEL, "beta": SETTING.beta, "ratio": SETTING.ratio},
        **boost.verdict(
            out,
            SETTING,
            scored(load(SET)),
            scored(load("judged-test")),
            known_set=(kq, boost.load(boost.dump_path(base, "gen", "1"))),
        ),
    }
    dest.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report
