"""The judged query set (plan step 3.6): 200 queries across the four query classes the
search distinguishes, so the judged pool measures more than citation-style sentences.

* 70 natural-language: citing sentences from CitCtx-dev (markers already removed).
* 70 keyword: the three most informative words of *other* CitCtx-dev sentences, in their
  original order (what someone types for the same need).
* 30 navigational: the exact title of a corpus paper.
* 30 author: the first author's surname plus the two most informative title words.

Never from LitSearch (test-only, doc 08 §2). Deterministic for a seed. Informativeness is
inverse document frequency over the corpus titles, a cheap stand-in for what a user would
pick as keywords.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq

COUNTS = {"natural": 70, "keyword": 70, "navigational": 30, "author": 30}
SEED = 20261224

STOP = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "here",
        "how",
        "however",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "more",
        "most",
        "much",
        "must",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "same",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "thus",
        "to",
        "too",
        "under",
        "until",
        "up",
        "use",
        "used",
        "uses",
        "using",
        "very",
        "via",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "yet",
        "you",
        "your",
        "et",
        "al",
        "e",
        "g",
        "i",
        "e",
        "eg",
        "ie",
        "respectively",
    ]
)
WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")


@dataclass(frozen=True, slots=True)
class JudgedQuery:
    qid: int
    cls: str
    query: str
    #: Where it came from: "citctx:<qid>" or "doc:<doc_id>".
    source: str


def words(text: str) -> list[str]:
    return [w for w in WORD.findall(text) if w.lower() not in STOP and len(w) >= 3]


def idf_table(titles: Iterable[str]) -> tuple[dict[str, float], float]:
    df: Counter[str] = Counter()
    n = 0
    for t in titles:
        n += 1
        df.update({w.lower() for w in words(t)})
    table = {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}
    return table, math.log(n + 1)  # unseen words count as rarest


def top_words(text: str, k: int, idf: dict[str, float], unseen: float) -> list[str]:
    seen: dict[str, tuple[float, int]] = {}
    for i, w in enumerate(words(text)):
        lw = w.lower()
        if lw not in seen:
            seen[lw] = (idf.get(lw, unseen), i)
    best = sorted(seen.items(), key=lambda kv: (-kv[1][0], kv[1][1]))[:k]
    return [w for w, _ in sorted(best, key=lambda kv: kv[1][1])]


def build(citctx_dev: Path, docs: Path, seed: int = SEED) -> list[JudgedQuery]:
    rng = random.Random(seed)  # noqa: S311 - seeded, reproducible sampling; not security
    sentences = [
        json.loads(line)
        for line in citctx_dev.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng.shuffle(sentences)
    table = pq.read_table(docs, columns=["doc_id", "title", "authors"])
    doc_ids: Sequence[int] = table.column("doc_id").to_pylist()
    titles: Sequence[str] = table.column("title").to_pylist()
    authors: Sequence[Sequence[str]] = table.column("authors").to_pylist()
    idf, unseen = idf_table(titles)

    out: list[JudgedQuery] = []

    def add(cls: str, query: str, source: str) -> None:
        out.append(JudgedQuery(len(out), cls, " ".join(query.split()), source))

    it = iter(sentences)
    while sum(q.cls == "natural" for q in out) < COUNTS["natural"]:
        s = next(it)
        if len(words(s["text"])) >= 5:
            add("natural", s["text"], f"citctx:{s['qid']}")
    while sum(q.cls == "keyword" for q in out) < COUNTS["keyword"]:
        s = next(it)
        kw = top_words(s["text"], 3, idf, unseen)
        if len(kw) == 3:
            add("keyword", " ".join(kw), f"citctx:{s['qid']}")

    order = list(range(len(doc_ids)))
    rng.shuffle(order)
    picks = iter(order)
    while sum(q.cls == "navigational" for q in out) < COUNTS["navigational"]:
        i = next(picks)
        if len(words(titles[i])) >= 4:
            add("navigational", titles[i], f"doc:{doc_ids[i]}")
    while sum(q.cls == "author" for q in out) < COUNTS["author"]:
        i = next(picks)
        names = authors[i]
        topic = top_words(titles[i], 2, idf, unseen)
        if names and len(topic) == 2:
            surname = names[0].split()[-1]
            if WORD.fullmatch(surname):
                add("author", f"{surname} {' '.join(topic)}", f"doc:{doc_ids[i]}")
    return out


def write(queries: Sequence[JudgedQuery], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")
