"""Crash safety of the resumable jobs: what a power cut leaves behind must not stop a rerun."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from rpde_pipeline import corpus, durable
from rpde_pipeline.judge import run as judge_run
from rpde_pipeline.normalize import Paper
from rpde_pipeline.selection import Era, Stratum, fetch_selected
from rpde_pipeline.sources.openalex import OpenAlexClient


def _client(cache: Path, handler: object) -> OpenAlexClient:
    c = OpenAlexClient(cache_dir=cache, api_key="k")  # type: ignore[arg-type]
    c._http = httpx.Client(
        base_url="https://api.openalex.org", transport=httpx.MockTransport(handler)
    )  # type: ignore[arg-type]
    return c


def test_write_bytes_durably_leaves_no_temp_file(tmp_path: Path) -> None:
    dest = tmp_path / "a.bin"
    durable.write_bytes_durably(dest, b"payload")
    assert dest.read_bytes() == b"payload"
    assert list(tmp_path.iterdir()) == [dest]


def test_a_nul_filled_cache_entry_is_fetched_again(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        return httpx.Response(200, json={"ok": 1})

    c = _client(tmp_path, handler)
    entry = tmp_path / f"{c.cache_key('/works', {'filter': 'x'})}.json.gz"
    entry.write_bytes(b"\x00" * 64)  # what the power cut of 2026-12-24 left
    assert c.get("/works", {"filter": "x"}) == {"ok": 1}
    assert len(calls) == 1 and c.cache_hits == 0
    assert json.loads(gzip.decompress(entry.read_bytes())) == {"ok": 1}  # repaired
    assert _client(tmp_path, handler).get("/works", {"filter": "x"}) == {"ok": 1}
    assert len(calls) == 1  # now served from the cache


def test_a_torn_part_is_fetched_again(tmp_path: Path) -> None:
    era = Era("t", 2020, 2020, 1, 1.0)
    plan = [(era, Stratum(2020, "https://openalex.org/subfields/1", 2), 2)]

    def handler(_req: httpx.Request) -> httpx.Response:
        work = {"id": "https://openalex.org/W1", "title": "Paper", "publication_year": 2020}
        return httpx.Response(200, json={"meta": {"next_cursor": None}, "results": [work]})

    parts = tmp_path / "parts"
    parts.mkdir()
    (parts / "2020-1.parquet").write_bytes(b"\x00" * 128)
    written: list[int] = []

    def write_part(papers: list[Paper], path: Path) -> None:
        written.append(len(papers))
        corpus.write_corpus(papers, path)

    r = fetch_selected(
        _client(tmp_path / "cache", handler), plan, parts, write_part, corpus.readable_parquet
    )
    assert (r.done, r.pending) == (1, 0) and written == [1]
    assert corpus.readable_parquet(parts / "2020-1.parquet")


def test_readable_parquet(tmp_path: Path) -> None:
    good = tmp_path / "good.parquet"
    pq.write_table(pa.table({"a": [1, 2]}), good)
    torn = tmp_path / "torn.parquet"
    torn.write_bytes(good.read_bytes()[:-20])
    assert corpus.readable_parquet(good)
    assert not corpus.readable_parquet(torn)
    assert not corpus.readable_parquet(tmp_path / "missing.parquet")


def test_judgement_log_survives_a_torn_tail(tmp_path: Path) -> None:
    log = tmp_path / "judgements.x.jsonl"
    log.write_bytes(
        b'{"qid": 0, "doc": 1, "M": 1, "T": 1, "O": 1}\r\n'
        b"\x00\x00\x00\x00\n"
        b'{"qid": 0, "doc": 2, "M": 2, "T"'  # cut mid-write
    )
    assert [(r["qid"], r["doc"]) for r in judge_run._judged(log)] == [(0, 1)]
    judge_run._end_with_newline(log)
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write('{"qid": 0, "doc": 3, "M": 3, "T": 3, "O": 3}\n')
    assert [r["doc"] for r in judge_run._judged(log)] == [1, 3]
