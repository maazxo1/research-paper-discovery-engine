import json
from pathlib import Path

from rpde_pipeline.sources.unarxive import (
    Instance,
    build_queries,
    citing_sentence,
    leaked,
    openalex_number,
    parse_line,
    sample_queries,
    write_queries,
)

PARA = (
    "Data: For sentiment analysis on Hindi-English CM tweets, we used the dataset provided "
    "by the organizers of Task 9 at SemEval-2020.\nThe training dataset consists of 14 "
    "thousand tweets.\nThe details of the dataset are given in [1]}. "
    "Transformers [2, 3] were fine-tuned as in [4]}.\n"
)


def _inst(marker: str, target: int, text: str = PARA) -> Instance:
    start = text.index(marker)
    line = json.dumps(
        {
            "_id": "x",
            "text": text,
            "marker": marker,
            "marker_offsets": [[start, start + len(marker)]],
            "label": f"https://openalex.org/W{target}",
        }
    )
    inst = parse_line(line)
    assert inst is not None
    return inst


def test_openalex_number() -> None:
    assert openalex_number("https://openalex.org/W3115081393") == 3115081393
    assert openalex_number("https://openalex.org/A1") == 0
    assert openalex_number("W12") == 0


def test_citing_sentence_removes_every_marker() -> None:
    q = citing_sentence(_inst("[1]", 1))
    assert q == "The details of the dataset are given in"
    q2 = citing_sentence(_inst("[4]", 4))
    assert "[" not in q2 and "]" not in q2 and "}" not in q2
    assert q2 == "Transformers were fine-tuned as in"


def test_short_sentences_take_the_previous_one() -> None:
    text = "We study long-range dependencies in language models carefully. See [5]}.\n"
    assert citing_sentence(_inst("[5]", 5, text)).startswith("We study long-range")


def test_parse_rejects_bad_rows() -> None:
    assert parse_line(json.dumps({"text": "a", "label": "x", "marker_offsets": [[0, 1]]})) is None
    bad_offsets = {"text": "ab", "label": "https://openalex.org/W1", "marker_offsets": [[1, 9]]}
    assert parse_line(json.dumps(bad_offsets)) is None


def test_queries_grade_cited_3_and_cocited_1_within_the_corpus() -> None:
    insts = [_inst("[1]", 10), _inst("[4]", 40), _inst("[2, 3]", 99)]
    qs = build_queries(insts, "train", in_corpus={10, 40}, drop=set())
    assert len(qs) == 2
    by_text = {q.text: q for q in qs}
    assert by_text["The details of the dataset are given in"].grades == {10: 3, 40: 1}
    assert by_text["Transformers were fine-tuned as in"].grades == {40: 3, 10: 1}
    # Paragraphs flagged as leaked produce nothing.
    assert build_queries(insts, "train", {10, 40}, drop={insts[0].paragraph}) == []


def test_leak_detection_and_deterministic_sampling(tmp_path: Path) -> None:
    assert leaked({"train": {"a", "b"}, "dev": {"b"}, "test": {"c"}}) == {"b"}
    qs = build_queries([_inst("[1]", 10), _inst("[4]", 40)], "dev", {10, 40}, set())
    assert sample_queries(qs, 1) == sample_queries(list(reversed(qs)), 1)
    assert write_queries(qs, tmp_path / "q.jsonl") == 2
    row = json.loads((tmp_path / "q.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert set(row) == {"qid", "split", "text", "paragraph", "grades"}
    assert all(k.startswith("W") for k in row["grades"])
