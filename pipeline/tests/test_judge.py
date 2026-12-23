from __future__ import annotations

import json
from typing import Any

import pytest

from rpde_pipeline.judge import agreement, umbrela
from rpde_pipeline.judge.ollama import Ollama


def test_prompt_keeps_umbrela_wording_and_clips_the_abstract() -> None:
    p = umbrela.prompt("graph  neural\nnetworks", "A  Title", "word " * 600)
    assert "Query: graph neural networks" in p
    assert "3 = represents that the passage is dedicated to the query" in p
    assert '{"M": score, "T": score, "O": score}' in p
    passage = p.split("Passage: ")[1].split("\n")[0]
    assert passage.startswith("A Title. word")
    assert passage.endswith(" …")
    assert len(passage) <= len("A Title. ") + umbrela.ABSTRACT_CHARS + 2
    assert umbrela.passage("Only a title", "") == "Only a title"


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[1, 2, 3]",
        '{"M": 1, "T": 2}',
        '{"M": 1, "T": 2, "O": 4}',
        '{"M": 1, "T": 2, "O": "3"}',
        '{"M": 1, "T": 2, "O": true}',
        '{"M": 1.5, "T": 2, "O": 3}',
    ],
)
def test_parse_rejects_anything_but_three_grades(text: str) -> None:
    with pytest.raises(umbrela.JudgementError):
        umbrela.parse(text)


def test_parse_reads_a_valid_answer() -> None:
    assert umbrela.parse('{"M": 2, "T": 3, "O": 2}') == umbrela.Judgement(2, 3, 2)


def test_client_retries_bad_answers_with_a_new_seed_and_turns_qwen_thinking_off() -> None:
    sent: list[dict[str, Any]] = []
    answers = ["oops", json.dumps({"M": 3, "T": 3, "O": 9}), json.dumps({"M": 3, "T": 2, "O": 3})]

    def post(p: dict[str, Any]) -> dict[str, Any]:
        sent.append(p)
        return {"message": {"content": answers[len(sent) - 1]}}

    j = Ollama("qwen3:8b", post=post).judge("q")
    assert j == umbrela.Judgement(3, 2, 3)
    assert [p["options"]["seed"] for p in sent] == [0, 1, 2]
    assert all(p["think"] is False and p["options"]["temperature"] == 0 for p in sent)
    assert sent[0]["format"] == umbrela.SCHEMA
    assert "think" not in Ollama("llama3.1:8b").payload("q", 0)


def test_client_gives_up_instead_of_guessing() -> None:
    with pytest.raises(RuntimeError, match="no valid judgement"):
        Ollama("llama3.1:8b", post=lambda _: {"message": {"content": "{}"}}).judge("q")


def test_kappa_matches_a_hand_computed_table() -> None:
    # 2×2 table [[20, 5], [10, 15]]: p_o = 0.7, p_e = (25·30 + 25·20) / 50² = 0.5, κ = 0.4.
    a = [0] * 25 + [1] * 25
    b = [0] * 20 + [1] * 5 + [0] * 10 + [1] * 15
    assert agreement.cohen_kappa(a, b, k=2) == pytest.approx(0.4)
    assert agreement.confusion(a, b, k=2).tolist() == [[20, 5], [10, 15]]


def test_kappa_edges_and_weighting() -> None:
    same = [0, 1, 2, 3, 3, 2]
    assert agreement.cohen_kappa(same, same) == pytest.approx(1.0)
    assert agreement.cohen_kappa([2, 2, 2], [2, 2, 2]) == 1.0
    # Off by one everywhere is a partial disagreement under quadratic weights, total without.
    a, b = [0, 1, 2, 3] * 5, [1, 2, 3, 2] * 5
    assert agreement.cohen_kappa(a, b, "quadratic") > agreement.cohen_kappa(a, b)
    with pytest.raises(ValueError):
        agreement.cohen_kappa([0, 4], [0, 1])
    with pytest.raises(ValueError):
        agreement.cohen_kappa([], [])
