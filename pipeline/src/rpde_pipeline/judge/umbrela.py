"""The UMBRELA relevance prompt (Upadhyay et al. 2024, arXiv:2406.06519), for papers.

UMBRELA reproduces the TREC (Bing) 0–3 relevance prompt with open models and agrees with
TREC assessors about as well as assessors agree with each other at run level. We keep its
wording and its three sub-scores (intent match M, trustworthiness T, final O) and ask for
them as JSON instead of the "##final score:" line, so the answer can be checked against a
schema rather than parsed out of free text. The passage is the paper's title and abstract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

#: Characters of abstract kept: ~300 tokens, enough for the claim and the method.
ABSTRACT_CHARS = 1200

PROMPT = """Given a query and a passage, you must provide a score on an integer scale of 0 to 3 with the following meanings:
0 = represent that the passage has nothing to do with the query,
1 = represents that the passage seems related to the query but does not answer it,
2 = represents that the passage has some answer for the query, but the answer may be a bit unclear, or hidden amongst extraneous information and
3 = represents that the passage is dedicated to the query and contains the exact answer.

Important Instruction: Assign category 1 if the passage is somewhat related to the topic but not completely, category 2 if passage presents something very important related to the entire topic but also has some extra information and category 3 if the passage only and entirely refers to the topic. If none of the above satisfies give it category 0.

Query: {query}
Passage: {passage}

Split this problem into steps:
Consider the underlying intent of the search.
Measure how well the content matches a likely intent of the query (M).
Measure how trustworthy the passage is (T).
Consider the aspects above and the relative importance of each, and decide on a final score (O).
Final score must be an integer value only.
Do not provide any code in result. Provide each score as JSON: {{"M": score, "T": score, "O": score}}, without providing any reasoning."""

#: JSON schema the model must follow (Ollama structured outputs).
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {k: {"type": "integer", "minimum": 0, "maximum": 3} for k in ("M", "T", "O")},
    "required": ["M", "T", "O"],
}


def passage(title: str, abstract: str) -> str:
    a = " ".join(abstract.split())
    if len(a) > ABSTRACT_CHARS:
        cut = a[:ABSTRACT_CHARS]
        a = cut[: cut.rfind(" ")] + " …" if " " in cut else cut
    t = " ".join(title.split())
    return f"{t}. {a}" if a else t


def prompt(query: str, title: str, abstract: str) -> str:
    return PROMPT.format(query=" ".join(query.split()), passage=passage(title, abstract))


@dataclass(frozen=True, slots=True)
class Judgement:
    m: int
    t: int
    o: int


class JudgementError(ValueError):
    """The model's answer does not follow the schema."""


def parse(text: str) -> Judgement:
    """Reads the model's JSON answer; anything but three integers 0..3 is an error."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise JudgementError(f"not JSON: {text[:80]!r}") from e
    if not isinstance(raw, dict):
        raise JudgementError(f"not an object: {text[:80]!r}")
    vals: list[int] = []
    for k in ("M", "T", "O"):
        v = raw.get(k)
        # bool is an int subclass: True must not pass as 1.
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 3:
            raise JudgementError(f"{k} = {v!r}")
        vals.append(v)
    return Judgement(*vals)
