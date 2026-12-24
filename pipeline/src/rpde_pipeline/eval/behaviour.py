"""Behaviour tests on a built index (doc 15 §3 step 6): `rpde {sample,full} behaviour --site d`.

Cases are derived from the corpus (`tools/eval-runner/src/behaviour.ts` checks them):

* **title**: a title no other paper shares (after lower-casing and collapsing spaces), of at
  least `MIN_TITLE_WORDS` content words, must find its paper first;
* **author**: the first author's surname plus the two most informative topical title words
  (the judged pool's vocabulary, `judge/queries.py`) must find the paper in the top 10.

Deterministic for a seed. The thresholds live in `behaviour.ts` and were fixed before the
first run on real data.
"""

from __future__ import annotations

import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from rpde_pipeline.judge.queries import WORD, vocabulary, words

log = logging.getLogger(__name__)

PER_KIND = 200
MIN_TITLE_WORDS = 5
SEED = 20261224


def _norm(title: str) -> str:
    return " ".join(title.lower().split())


def cases(docs: Path, per_kind: int = PER_KIND, seed: int = SEED) -> list[dict[str, Any]]:
    t = pq.read_table(docs, columns=["doc_id", "title", "abstract", "authors"])
    ids: list[int] = t.column("doc_id").to_pylist()
    titles: list[str] = [x or "" for x in t.column("title").to_pylist()]
    authors: list[list[str] | None] = t.column("authors").to_pylist()
    seen = Counter(_norm(x) for x in titles)
    vocab = vocabulary(titles, t.column("abstract").to_pylist())
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    order = list(range(len(ids)))
    rng.shuffle(order)
    out: list[dict[str, Any]] = []
    picks = iter(order)
    n_title = 0
    for i in picks:
        if n_title == per_kind:
            break
        if seen[_norm(titles[i])] == 1 and len(words(titles[i])) >= MIN_TITLE_WORDS:
            out.append({"qid": len(out), "kind": "title", "query": titles[i], "expect": ids[i]})
            n_title += 1
    n_author = 0
    for i in picks:
        if n_author == per_kind:
            break
        names = authors[i] or []
        surname = names[0].split()[-1] if names and names[0].split() else ""
        topic = vocab.top(titles[i], 2)
        if WORD.fullmatch(surname) and len(topic) == 2:
            q = f"{surname} {' '.join(topic)}"
            out.append({"qid": len(out), "kind": "author", "query": q, "expect": ids[i]})
            n_author += 1
    return out


def run(out: Path, site: Path) -> Path:
    from rpde_pipeline.ltr.data import embed, runner

    out, site = out.resolve(), site.resolve()
    d = out / "behaviour"
    d.mkdir(parents=True, exist_ok=True)
    cs = cases(out / "docs.parquet")
    with (d / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for c in cs:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    runner("prepare", "--in", str(out), script="behaviour")
    embed(d / "queries.parsed.jsonl", d / "qvec.f4.npy")
    runner("run", "--in", str(out), "--site", str(site), script="behaviour")
    return d / "report.json"
