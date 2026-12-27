"""The judged query set (plan step 3.6): 200 queries across the four query classes the
search distinguishes, so the judged pool measures more than citation-style sentences.

* 70 natural-language: citing sentences from CitCtx-dev (markers already removed).
* 70 keyword: the three most informative *topical* words of other CitCtx-dev sentences,
  in their original order (what someone types for the same need).
* 30 navigational: the exact title of a corpus paper.
* 30 author: the first author's surname plus the two most informative topical title words.

Never from LitSearch (test-only, doc 08 §2). Deterministic for a seed.

A word is *topical* when authors put it in titles: it appears in at least
`MIN_TITLE_DF` titles and in titles at least `MIN_TITLE_SHARE` times as often as in
abstracts. That drops the discourse words of citing sentences ("shown" 0.000, "proposed"
0.002, "works" 0.017 on the sample) and keeps topic words ("segmentation" 0.47,
"multiplex" 0.73, "walk" 0.21). Among topical words, informativeness is inverse document
frequency over titles. A first version ranked every word by title IDF and counted unseen
words as rarest, which produced keyword queries such as "quantitatively shown ref".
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
MIN_TITLE_DF = 5
MIN_TITLE_SHARE = 0.02
#: Debris where citation markers were cut out: ",,", " ,", "()", "[]", "as in ." …
_EMPTY_BRACKETS = re.compile(r"\(\s*[,;]*\s*\)|\[\s*[,;]*\s*\]")
_PUNCT_RUN = re.compile(r"\s*([,;])(?:\s*[,;])+")
_SPACE_PUNCT = re.compile(r"\s+([,.;:])")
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


def tidy(text: str) -> str:
    """A citing sentence without the punctuation left where markers were removed."""
    t = _EMPTY_BRACKETS.sub("", text)
    t = _PUNCT_RUN.sub(r"\1", t)
    t = _SPACE_PUNCT.sub(r"\1", t)
    t = re.sub(r"(^|[(\s])[,;]\s*", r"\1", t)  # a list that now starts with a comma
    return " ".join(t.split())


@dataclass(frozen=True)
class Vocabulary:
    idf: dict[str, float]  # over titles, topical words only

    def top(self, text: str, k: int) -> list[str]:
        """The k most informative topical words of `text`, in their order in the text."""
        seen: dict[str, tuple[float, int]] = {}
        for i, w in enumerate(words(text)):
            lw = w.lower()
            if lw in self.idf and lw not in seen:
                seen[lw] = (self.idf[lw], i)
        best = sorted(seen.items(), key=lambda kv: (-kv[1][0], kv[1][1]))[:k]
        return [w for w, _ in sorted(best, key=lambda kv: kv[1][1])]


def vocabulary(
    titles: Iterable[str],
    abstracts: Iterable[str],
    min_df: int = MIN_TITLE_DF,
    min_share: float = MIN_TITLE_SHARE,
) -> Vocabulary:
    tdf: Counter[str] = Counter()
    adf: Counter[str] = Counter()
    n = 0
    for t in titles:
        n += 1
        tdf.update({w.lower() for w in words(t or "")})
    for a in abstracts:
        adf.update({w.lower() for w in words(a or "")})
    idf = {
        w: math.log((n + 1) / (c + 0.5))
        for w, c in tdf.items()
        if c >= min_df and c / (adf[w] + 1) >= min_share
    }
    return Vocabulary(idf)


def build(citctx_dev: Path, docs: Path, seed: int = SEED) -> list[JudgedQuery]:
    rng = random.Random(seed)  # noqa: S311 - seeded, reproducible sampling; not security
    sentences = [
        json.loads(line)
        for line in citctx_dev.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng.shuffle(sentences)
    table = pq.read_table(docs, columns=["doc_id", "title", "abstract", "authors"])
    doc_ids: Sequence[int] = table.column("doc_id").to_pylist()
    titles: Sequence[str] = table.column("title").to_pylist()
    authors: Sequence[Sequence[str]] = table.column("authors").to_pylist()
    vocab = vocabulary(titles, table.column("abstract").to_pylist())

    out: list[JudgedQuery] = []

    def add(cls: str, query: str, source: str) -> None:
        out.append(JudgedQuery(len(out), cls, " ".join(query.split()), source))

    it = iter(sentences)
    while sum(q.cls == "natural" for q in out) < COUNTS["natural"]:
        s = next(it)
        text = tidy(s["text"])
        if len(words(text)) >= 5:
            add("natural", text, f"citctx:{s['qid']}")
    while sum(q.cls == "keyword" for q in out) < COUNTS["keyword"]:
        s = next(it)
        kw = vocab.top(s["text"], 3)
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
        topic = vocab.top(titles[i], 2)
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
