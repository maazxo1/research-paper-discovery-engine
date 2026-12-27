"""Generated training queries for the learned ranker (doc 15 §3 steps 1–2, ADR-034).

The ranker trained on citation contexts learned popularity, because almost every cited
paper is a popular one. These queries are written *from* papers sampled evenly across the
five corpus popularity strata, so a well-cited paper is no more likely to be an answer than
an obscure one:

* **natural** (35%) and **keyword** (35%): `qwen3:8b` reads the title and abstract and writes
  what a researcher who has not seen the paper might type (InPars, Promptagator). Answers
  that copy the title or name "this paper" are rejected and asked again.
* **navigational** (15%): a leading fragment of the title (at least 4 words or 60% of it),
  what people paste when looking for a paper they know.
* **author** (15%): the first author's surname and two topical title words, as in the
  judged pool (`queries.py`).

Never from a LitSearch gold paper, a CitCtx dev/test target, or a paper a judged-pool query
was written from, so none of the held-out sets leaks into training. Deterministic for a seed;
the LLM step is cached per paper and resumable.

After pooling (`pool.ts --set gen`), `consistent` keeps a query only if its source paper is
among the fused candidates the ranker reorders: a ranker cannot learn from a query whose
answer it never sees.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from rpde_pipeline.judge.jsonlog import SYNC_EVERY, open_for_append, read_log, sync
from rpde_pipeline.judge.queries import WORD, Vocabulary, vocabulary, words
from rpde_pipeline.ltr.popularity import BUCKETS, bucket_of, corpus_percentiles

log = logging.getLogger(__name__)

GENERATOR = "qwen3:8b"
SEED = 20261224
#: Papers per popularity stratum; ~20% are expected to fail the consistency filter.
PER_BUCKET = 250
SHARES = {"natural": 0.35, "keyword": 0.35, "navigational": 0.15, "author": 0.15}
#: Generated qids start here, clear of the judged pool's (0..199) and LitSearch's.
QID_BASE = 100_000
MIN_ABSTRACT_CHARS = 300
MIN_TITLE_WORDS = 4
TEMPERATURE = 0.3

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
}

PROMPTS = {
    "natural": (
        "You are helping to build a test set for a search engine over computer-science "
        "papers. Below is one paper. Write one search query that a researcher who has NOT "
        "read this paper might type when looking for work like it: a question or request "
        "of 8 to 25 words about the problem it studies or the approach it takes.\n"
        "Rules: do not copy the title; do not use a name the paper invents for its own "
        "method, model or dataset; do not say 'this paper'.\n\n"
        'Title: {title}\nAbstract: {abstract}\n\nAnswer in JSON: {{"query": "..."}}'
    ),
    "keyword": (
        "You are helping to build a test set for a search engine over computer-science "
        "papers. Below is one paper. Write the 2 to 4 keywords a researcher who has NOT read "
        "this paper might type into a search box when looking for work like it.\n"
        "Rules: keywords only, no full sentence; do not copy the title; do not use a name "
        "the paper invents for its own method, model or dataset.\n\n"
        'Title: {title}\nAbstract: {abstract}\n\nAnswer in JSON: {{"query": "..."}}'
    ),
}
_THIS_PAPER = re.compile(r"\b(this|the)\s+(paper|work|study|article)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Source:
    doc: int
    bucket: int
    cls: str
    title: str
    abstract: str
    first_author: str


@dataclass(frozen=True, slots=True)
class GeneratedQuery:
    qid: int
    cls: str
    query: str
    #: "doc:<doc_id>", the paper the query was written from.
    source: str
    bucket: int


def class_counts(n: int, shares: dict[str, float] = SHARES) -> dict[str, int]:
    """Largest-remainder split of n into the classes, so the counts add up to n exactly."""
    raw = {c: n * s for c, s in shares.items()}
    out = {c: math.floor(v) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: (out[c] - raw[c], c))[: n - sum(out.values())]:
        out[c] += 1
    return out


def excluded_docs(out: Path) -> set[int]:
    """Papers that answer a held-out query: LitSearch gold, CitCtx dev/test targets, and
    the papers the judged pool's queries were written from."""
    ex: set[int] = set()
    lit = out / "eval" / "queries.jsonl"
    if lit.exists():
        for r in read_log(lit):
            ex.update(int(d) for d in r["gold"])
    oa: set[str] = set()
    for split in ("dev", "test"):
        for r in read_log(out / "citctx" / f"{split}.jsonl"):
            oa.update(r["grades"])
    if oa:
        t = pq.read_table(out / "docs.parquet", columns=["doc_id", "openalex_id"])
        ex.update(
            d
            for d, o in zip(
                t.column("doc_id").to_pylist(), t.column("openalex_id").to_pylist(), strict=True
            )
            if o in oa
        )
    for r in read_log(out / "judge" / "queries.jsonl"):
        if str(r["source"]).startswith("doc:"):
            ex.add(int(str(r["source"])[4:]))
    return ex


def pick_sources(
    docs: Path, excluded: set[int], per_bucket: int = PER_BUCKET, seed: int = SEED
) -> list[Source]:
    """`per_bucket` eligible papers from each popularity stratum, classes assigned evenly."""
    t = pq.read_table(docs, columns=["doc_id", "title", "abstract", "authors", "cited_by"])
    ids = np.asarray(t.column("doc_id").to_pylist(), dtype=np.int64)
    buckets = bucket_of(corpus_percentiles(np.asarray(t.column("cited_by").to_pylist())))
    titles: Sequence[str] = t.column("title").to_pylist()
    abstracts: Sequence[str] = t.column("abstract").to_pylist()
    authors: Sequence[Sequence[str] | None] = t.column("authors").to_pylist()
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    out: list[Source] = []
    for b in range(BUCKETS):
        rows = [
            i
            for i in np.flatnonzero(buckets == b).tolist()
            if int(ids[i]) not in excluded
            and len(abstracts[i] or "") >= MIN_ABSTRACT_CHARS
            and len(words(titles[i] or "")) >= MIN_TITLE_WORDS
        ]
        if len(rows) < per_bucket:
            raise ValueError(f"stratum {b}: {len(rows)} eligible papers < {per_bucket}")
        chosen = rng.sample(rows, per_bucket)
        classes = [c for c, k in class_counts(per_bucket).items() for _ in range(k)]
        rng.shuffle(classes)
        for i, cls in zip(chosen, classes, strict=True):
            names = authors[i] or []
            out.append(
                Source(int(ids[i]), b, cls, titles[i], abstracts[i], names[0] if names else "")
            )
    return out


def _title_words(text: str) -> list[str]:
    return [w.lower() for w in words(text)]


def copies_title(query: str, title: str, run: int = 4) -> bool:
    """True when the query repeats `run` consecutive content words of the title."""
    q, t = " ".join(_title_words(query)), _title_words(title)
    return any(" ".join(t[i : i + run]) in q for i in range(len(t) - run + 1))


def accept(cls: str, title: str) -> Callable[[str], str | None]:
    """Parses and checks one LLM answer; None asks for another try."""

    def check(raw: str) -> str | None:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return None
        q = " ".join(str(obj.get("query", "") if isinstance(obj, dict) else "").split())
        q = q.strip(" \"'")
        n = len(q.split())
        if cls == "natural":
            ok = 6 <= n <= 30 and not _THIS_PAPER.search(q)
        else:
            ok = 1 <= n <= 5 and len(q) <= 60 and not q.endswith((".", "?"))
        if not ok or copies_title(q, title):
            return None
        return q

    return check


def navigational(title: str, rng: random.Random) -> str:
    toks = title.split()
    k = rng.randint(min(len(toks), max(MIN_TITLE_WORDS, math.ceil(0.6 * len(toks)))), len(toks))
    return " ".join(toks[:k]).rstrip(":,;-")


def author_query(src: Source, vocab: Vocabulary) -> str | None:
    surname = src.first_author.split()[-1] if src.first_author.split() else ""
    topic = vocab.top(src.title, 2)
    if not WORD.fullmatch(surname) or len(topic) != 2:
        return None
    return f"{surname} {' '.join(topic)}"


def generated_path(out: Path) -> Path:
    return out / "gen" / "generated.jsonl"


def generate(
    out: Path,
    sources: Sequence[Source],
    client: Callable[[str, str, str], str | None],
) -> int:
    """LLM queries for the natural and keyword sources, cached per paper (resumable).

    `client(cls, title, abstract)` returns an accepted query or None (gave up)."""
    dest = generated_path(out)
    done = {int(r["doc"]) for r in read_log(dest)}
    todo = [s for s in sources if s.cls in PROMPTS and s.doc not in done]
    with open_for_append(dest) as f:
        for i, s in enumerate(todo):
            q = client(s.cls, s.title, s.abstract)
            f.write(json.dumps({"doc": s.doc, "cls": s.cls, "query": q}, ensure_ascii=False) + "\n")
            if (i + 1) % SYNC_EVERY == 0:
                sync(f)
                log.info("generated %d / %d", i + 1, len(todo))
    return len(todo)


def ollama_client(model: str = GENERATOR) -> tuple[Callable[[str, str, str], str | None], Any]:
    from rpde_pipeline.judge.ollama import Ollama

    o = Ollama(model)

    def ask(cls: str, title: str, abstract: str) -> str | None:
        text = PROMPTS[cls].format(
            title=" ".join(title.split()), abstract=" ".join(abstract.split())
        )
        return o.complete(text, SCHEMA, accept(cls, title), TEMPERATURE)

    return ask, o


def assemble(out: Path, sources: Sequence[Source], seed: int = SEED) -> list[GeneratedQuery]:
    """The query set: cached LLM queries plus the template classes, in source order."""
    llm = {int(r["doc"]): r["query"] for r in read_log(generated_path(out))}
    vocab: Vocabulary | None = None
    rng = random.Random(seed + 1)  # noqa: S311 - reproducible sampling, not security
    qs: list[GeneratedQuery] = []
    for s in sources:
        if s.cls in PROMPTS:
            q = llm.get(s.doc)
        elif s.cls == "navigational":
            q = navigational(s.title, rng)
        else:
            if vocab is None:
                t = pq.read_table(out / "docs.parquet", columns=["title", "abstract"])
                vocab = vocabulary(t.column("title").to_pylist(), t.column("abstract").to_pylist())
            q = author_query(s, vocab)
        if q:
            qs.append(GeneratedQuery(QID_BASE + len(qs), s.cls, q, f"doc:{s.doc}", s.bucket))
    return qs


def write_queries(queries: Sequence[GeneratedQuery], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="\n") as f:
        for q in queries:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")
    return dest


def consistent(out: Path) -> dict[str, Any]:
    """Keeps the queries whose source paper is among their own fused candidates."""
    g = out / "gen"
    meta = {int(r["qid"]): r for r in read_log(g / "pool.meta.jsonl")}
    qs = list(read_log(g / "queries.jsonl"))
    kept = [q for q in qs if meta.get(int(q["qid"]), {}).get("source_rank") is not None]
    with (g / "queries.kept.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for q in kept:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    by: dict[str, list[int]] = {}
    for q in qs:
        by.setdefault(f"{q['cls']}/b{q['bucket']}", [0, 0])
        by[f"{q['cls']}/b{q['bucket']}"][0] += 1
    for q in kept:
        by[f"{q['cls']}/b{q['bucket']}"][1] += 1
    return {"queries": len(qs), "kept": len(kept), "by_class_bucket": by}


def sources_path(out: Path) -> Path:
    return out / "gen" / "sources.jsonl"


def write_sources(sources: Sequence[Source], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="\n") as f:
        for s in sources:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
    return dest


def read_sources(path: Path) -> list[Source]:
    return [Source(**r) for r in read_log(path)]
