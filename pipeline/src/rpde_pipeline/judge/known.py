"""Known-paper searches on the full index (ADR-047): does a search find the paper it was
written from?

The AI judge grades topic match only, so graded queries cannot show whether the paper people
usually look for comes first. These searches can: the right answer is the source paper, and
no grading is needed. Two groups of sources:

* **levels** 0..4: the same number of papers from each corpus popularity stratum. They show
  whether a change hurts little-cited papers.
* **cited** (`CITED`): papers drawn with probability proportional to their citations. Their
  plain average is an unbiased estimate of the citation-weighted success, under the stated
  assumption that a paper is looked for about as often as it is cited.

Queries come from `generate.py` (Qwen for keyword and natural, a template for author; no
title queries, which the behaviour test covers). Sources exclude LitSearch answers, the daily
check's papers, and papers any earlier query was written from. Files use the `gen/` layout of
the profile, so `judge gen run|assemble|pool` work unchanged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from rpde_pipeline.config import REPO
from rpde_pipeline.judge import generate
from rpde_pipeline.judge.jsonlog import read_log
from rpde_pipeline.judge.queries import words
from rpde_pipeline.ltr.popularity import BUCKETS, bucket_of, corpus_percentiles

log = logging.getLogger(__name__)

SEED = 20261226
PER_LEVEL = 150
N_CITED = 600
#: `Source.bucket` of the citation-proportional group.
CITED = BUCKETS
SHARES = {"natural": 0.4, "keyword": 0.4, "author": 0.2}
#: Of every 3 queries in a (group, class): 2 tune, 1 confirms.
TUNE, CONFIRM = "tune", "confirm"
CANARY = REPO / "apps" / "web" / "scripts" / "canary-cases.ts"
#: Papers that exposed the problem but are not in the daily check.
SEEN_TITLES = ("Unpaired Image-to-Image Translation Using Cycle-Consistent Adversarial Networks",)
_TITLE = re.compile(r"(?:byTitle\(|title:\s*)\"((?:[^\"\\]|\\.)*)\"")


def _norm(title: str) -> str:
    return re.sub(r"[^\w]+", " ", title.lower()).strip()


def canary_titles(source: str) -> set[str]:
    """Normalised titles of the daily check's expected papers, read from its TypeScript."""
    found = {_norm(t) for t in _TITLE.findall(source)}
    if len(found) < 15:
        raise RuntimeError(f"only {len(found)} daily-check titles found: has its format changed?")
    return found | {_norm(t) for t in SEEN_TITLES}


def doc_map(old_docs: Path, new_docs: Path) -> dict[int, int]:
    """Doc ids of one index → doc ids of another, by OpenAlex id, else by S2 id."""
    cols = ["doc_id", "openalex_id", "s2_corpus_id"]
    new = pq.read_table(new_docs, columns=cols).to_pydict()
    by_oa = {o: d for o, d in zip(new["openalex_id"], new["doc_id"], strict=True) if o}
    by_s2 = {s: d for s, d in zip(new["s2_corpus_id"], new["doc_id"], strict=True) if s}
    old = pq.read_table(old_docs, columns=cols).to_pydict()
    out: dict[int, int] = {}
    for d, o, s in zip(old["doc_id"], old["openalex_id"], old["s2_corpus_id"], strict=True):
        hit = by_oa.get(o) if o else None
        if hit is None and s:
            hit = by_s2.get(s)
        if hit is not None:
            out[d] = hit
    return out


def earlier_sources(sample: Path, to_new: dict[int, int]) -> set[int]:
    docs = {int(r["doc"]) for r in read_log(sample / "gen" / "sources.jsonl")}
    for r in read_log(sample / "judge" / "queries.jsonl"):
        if str(r["source"]).startswith("doc:"):
            docs.add(int(str(r["source"])[4:]))
    return {to_new[d] for d in docs if d in to_new}


def proportional(rows: np.ndarray, weight: np.ndarray, k: int, rng: np.random.Generator) -> Any:
    """`k` distinct rows, drawn one after another with probability proportional to weight."""
    w = weight.astype(np.float64)
    if int((w > 0).sum()) < k:
        raise ValueError(f"only {int((w > 0).sum())} rows with weight for {k} draws")
    return rng.choice(rows, size=k, replace=False, p=w / w.sum())


def pick(
    docs: Path,
    excluded: set[int],
    skip_titles: set[str],
    per_level: int = PER_LEVEL,
    n_cited: int = N_CITED,
    seed: int = SEED,
) -> list[generate.Source]:
    """The sources, both groups disjoint. Only the chosen rows' texts become Python objects."""
    t = pq.read_table(docs, columns=["doc_id", "title", "abstract", "authors", "cited_by"])
    ids = t.column("doc_id").to_numpy()
    cited = t.column("cited_by").to_numpy()
    long_enough = pc.fill_null(
        pc.greater_equal(pc.utf8_length(t.column("abstract")), generate.MIN_ABSTRACT_CHARS), False
    ).to_numpy()
    ok = np.zeros(len(ids), dtype=bool)
    for i, title in enumerate(t.column("title").to_pylist()):
        ok[i] = (
            bool(long_enough[i])
            and int(ids[i]) not in excluded
            and len(words(title or "")) >= generate.MIN_TITLE_WORDS
            and _norm(title) not in skip_titles
        )
    buckets = bucket_of(corpus_percentiles(cited))
    rng = np.random.default_rng(seed)
    rows = np.flatnonzero(ok)
    heavy = proportional(rows, cited[rows], n_cited, rng)
    ok[heavy] = False
    groups = [(CITED, heavy)]
    for b in range(BUCKETS):
        level = np.flatnonzero(ok & (buckets == b))
        if len(level) < per_level:
            raise ValueError(f"level {b}: {len(level)} eligible papers < {per_level}")
        groups.append((b, rng.choice(level, size=per_level, replace=False)))
    out: list[generate.Source] = []
    for b, chosen in groups:
        counts = generate.class_counts(len(chosen), SHARES)
        classes = [c for c, k in counts.items() for _ in range(k)]
        rng.shuffle(classes)
        for r, cls in zip(t.take(pa.array(chosen)).to_pylist(), classes, strict=True):
            first = r["authors"][0] if r["authors"] else ""
            out.append(generate.Source(int(r["doc_id"]), b, cls, r["title"], r["abstract"], first))
    return out


def split_of(queries: Iterable[dict[str, Any]], seed: int = SEED) -> dict[int, str]:
    """Query id → tune or confirm, two to one within each (group, class)."""
    groups: dict[tuple[int, str], list[int]] = {}
    for q in queries:
        groups.setdefault((int(q["bucket"]), str(q["cls"])), []).append(int(q["qid"]))
    out: dict[int, str] = {}
    for qids in groups.values():
        ranked = sorted(qids, key=lambda q: hashlib.sha256(f"{seed}:{q}".encode()).hexdigest())
        out.update({q: CONFIRM if i % 3 == 2 else TUNE for i, q in enumerate(ranked)})
    return out


def make_sources(out: Path, sample: Path) -> Path:
    docs = out / "docs.parquet"
    excluded = generate.excluded_docs(out) | earlier_sources(
        sample, doc_map(sample / "docs.parquet", docs)
    )
    src = pick(docs, excluded, canary_titles(CANARY.read_text(encoding="utf-8")))
    log.info("%d known-paper sources (%d papers excluded)", len(src), len(excluded))
    return generate.write_sources(src, generate.sources_path(out))


def graded(out: Path, sample: Path, model: str) -> dict[str, int]:
    """The sample's judged queries for this index, in `judge/`: papers mapped by
    their ids, existing grades carried over, so only new pairs need the judge."""
    from rpde_pipeline.judge.run import judgements_path

    to_new = doc_map(sample / "docs.parquet", out / "docs.parquet")
    src = {int(r["qid"]): str(r["source"]) for r in read_log(sample / "gen" / "queries.kept.jsonl")}
    j = out / "judge"
    j.mkdir(parents=True, exist_ok=True)
    kept: set[int] = set()
    with (j / "queries.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for split in ("dev", "test", "train"):
            for r in read_log(sample / "ltr" / f"judged-{split}.queries.jsonl"):
                qid = int(r["key"])
                kept.add(qid)
                row = {"qid": qid, "cls": r["cls"], "query": r["query"], "split": split}
                doc = to_new[int(src[qid].removeprefix("doc:"))]
                row |= {"bucket": r["bucket"], "source": f"doc:{doc}"}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    dest = judgements_path(out, model)
    have = {(int(r["qid"]), int(r["doc"])) for r in read_log(dest)}
    carried = lost = 0
    with dest.open("a", encoding="utf-8", newline="\n") as f:
        for r in read_log(judgements_path(sample, model, "gen")):
            qid = int(r["qid"])
            if qid not in kept:
                continue
            new = to_new.get(int(r["doc"]))
            if new is None:
                lost += 1
            elif (qid, new) not in have:
                have.add((qid, new))
                f.write(json.dumps({**r, "doc": new}) + "\n")
                carried += 1
    return {"queries": len(kept), "grades_carried": carried, "papers_not_in_index": lost}
