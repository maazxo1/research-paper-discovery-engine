"""CitCtx-RPDE: citation-context queries from unarXive citrec (plan step 3.6, doc 08 §2).

Source: `saier/unarXive_citrec` on Hugging Face (CC BY-SA 4.0; Saier, Krause & Färber,
"unarXive 2022", JCDL 2023). Each instance is one paragraph of a computer-science arXiv paper
with one marked citation, whose target is given as an **OpenAlex work id**, the same id our
corpus uses, so no matching step is needed.

A query is built the way a researcher would search when writing that sentence:

- the **citing sentence** (plus the previous one when it is shorter than 8 words), with every
  citation marker removed, so the query cannot leak the answer's marker;
- graded targets: the cited paper is **3**; other papers cited in the same paragraph are
  **1** (co-cited, related but not what this sentence needed);
- only targets that are in our corpus count; a query needs its grade-3 target in the corpus.

Splits follow the dataset's own train/validation/test files. The dataset has no citing-paper
id, so leakage is controlled at the **paragraph** level: a paragraph whose text appears in
more than one split is dropped everywhere. LitSearch is never used here.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

SPLITS = {"train": "train.jsonl", "dev": "dev.jsonl", "test": "test.jsonl"}
OPENALEX_PREFIX = "https://openalex.org/W"
MIN_WORDS = 8

# Citation markers as unarXive renders them: [1], [2, 3], [4-6], [7]} and {{cite:...}}.
_MARKER = re.compile(r"\{\{cite:[^}]*\}\}|\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]\}?")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])|\n+")
_SPACES = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?])")


@dataclass(frozen=True)
class Instance:
    paragraph: str  # sha1 of the paragraph text
    text: str
    start: int  # offset of the target's marker
    end: int
    target: int  # OpenAlex work number (W…)


@dataclass
class Query:
    qid: str
    split: str
    text: str
    paragraph: str
    grades: dict[int, int] = field(default_factory=dict)  # OpenAlex work number → grade


def openalex_number(url: str) -> int:
    if not url.startswith(OPENALEX_PREFIX):
        return 0
    tail = url[len(OPENALEX_PREFIX) :]
    return int(tail) if tail.isdigit() else 0


def parse_line(line: str) -> Instance | None:
    row = json.loads(line)
    target = openalex_number(str(row.get("label") or ""))
    offsets = row.get("marker_offsets") or []
    text = str(row.get("text") or "")
    if not target or not offsets or not text:
        return None
    start, end = int(offsets[0][0]), int(offsets[0][1])
    if not 0 <= start < end <= len(text):
        return None
    digest = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()
    return Instance(digest, text, start, end, target)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, pos = [], 0
    for m in _SENTENCE_END.finditer(text):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(text)))
    return [(a, b) for a, b in spans if b > a]


def citing_sentence(inst: Instance) -> str:
    """The sentence holding the marker (plus the previous one if short), markers removed."""
    spans = sentence_spans(inst.text)
    k = next((i for i, (a, b) in enumerate(spans) if a <= inst.start < b), len(spans) - 1)
    a, b = spans[k]
    text = inst.text[a:b]
    if len(text.split()) < MIN_WORDS and k > 0:
        a = spans[k - 1][0]
        text = inst.text[a:b]
    clean = _MARKER.sub(" ", text)
    clean = _SPACES.sub(" ", clean).strip()
    clean = _SPACE_BEFORE_PUNCT.sub(r"\1", clean)
    return clean.rstrip(" ,;:.")


def read_instances(path: Path) -> Iterator[Instance]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            inst = parse_line(line)
            if inst is not None:
                yield inst


def paragraph_splits(raw: Path) -> dict[str, set[str]]:
    """Paragraph hashes per split (one pass over each file)."""
    out: dict[str, set[str]] = {}
    for split, name in SPLITS.items():
        out[split] = {i.paragraph for i in read_instances(raw / name)}
    return out


def leaked(splits: dict[str, set[str]]) -> set[str]:
    """Paragraphs present in more than one split."""
    seen: dict[str, int] = {}
    for paras in splits.values():
        for p in paras:
            seen[p] = seen.get(p, 0) + 1
    return {p for p, n in seen.items() if n > 1}


def build_queries(
    instances: Iterable[Instance], split: str, in_corpus: set[int], drop: set[str]
) -> list[Query]:
    """One query per (paragraph, citing sentence), streaming: only the citing sentences of
    in-corpus targets are kept, never whole paragraphs (2M training paragraphs are ~5 GB)."""
    cited: dict[str, set[int]] = {}
    by_key: dict[tuple[str, str], Query] = {}
    for inst in instances:
        if inst.paragraph in drop or inst.target not in in_corpus:
            continue
        cited.setdefault(inst.paragraph, set()).add(inst.target)
        text = citing_sentence(inst)
        if len(text.split()) < 4:
            continue
        key = (inst.paragraph, text)
        q = by_key.get(key)
        if q is None:
            qid = hashlib.sha1(f"{inst.paragraph}\n{text}".encode(), usedforsecurity=False)
            q = Query(qid.hexdigest()[:16], split, text, inst.paragraph)
            by_key[key] = q
        q.grades[inst.target] = 3
    for q in by_key.values():
        for t in cited[q.paragraph]:
            q.grades.setdefault(t, 1)
    return list(by_key.values())


def sample_queries(queries: list[Query], n: int) -> list[Query]:
    """A deterministic sample: the n queries with the smallest ids (ids are hashes)."""
    return sorted(queries, key=lambda q: q.qid)[:n]


def write_queries(queries: Iterable[Query], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for q in queries:
            row = {
                "qid": q.qid,
                "split": q.split,
                "text": q.text,
                "paragraph": q.paragraph,
                "grades": {f"W{k}": v for k, v in sorted(q.grades.items())},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n
