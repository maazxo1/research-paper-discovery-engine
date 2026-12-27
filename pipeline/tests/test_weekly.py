"""The weekly merge (ADR-042): reading D1, merging without moving rows, purging."""

import base64
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rpde_pipeline.config import REPO
from rpde_pipeline.corpus import QualityGateError, read_corpus, write_corpus
from rpde_pipeline.normalize import Paper
from rpde_pipeline.weekly import delta, run
from rpde_pipeline.weekly import merge as m
from rpde_pipeline.weekly.delta import DELTA_ID_BASE as BASE
from rpde_pipeline.weekly.delta import Query, purge_papers, purge_statements, read_delta
from rpde_pipeline.weekly.enrich import enrich
from rpde_pipeline.weekly.gate import failures
from rpde_pipeline.weekly.intake import insert_sql, unknown

DIM = 1024
MODEL = "test-model"
LONG = "A Sufficiently Long Paper Title About Retrieval"


def _db() -> tuple[sqlite3.Connection, Query]:
    """A database with the Worker's own migrations, so a schema change breaks this test."""
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    for path in sorted((REPO / "apps/worker/migrations").glob("*.sql")):
        con.executescript(path.read_text(encoding="utf-8"))

    def query(sql: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for statement in filter(str.strip, sql.split(";")):
            rows = [dict(r) for r in con.execute(statement).fetchall()]
        con.commit()
        return rows

    return con, query


def _add(con: sqlite3.Connection, seq: int, *, embedded: bool = True) -> None:
    """One paper, stored the way the Worker's ingest stores it."""
    pid, title = BASE + seq, f"paper{seq} about topic{seq}"
    vec = base64.b64encode(np.full(DIM, seq, "<f2").tobytes()).decode() if embedded else None
    con.execute(
        "INSERT INTO delta_papers (id, arxiv_id, title, abstract, authors, authors_json, year,"
        " pub_date, field, flags, source, source_updated_at, embed_model, vec)"
        " VALUES (?, ?, ?, 'text', 'Ada', '[\"Ada\"]', 2026, '2026-12-20', 1, 9,"
        " 'arxiv', '', ?, ?)",
        (pid, f"2612.{seq:05}", title, MODEL if embedded else None, vec),
    )
    con.execute(
        "INSERT INTO delta_fts (rowid, title, abstract, authors) VALUES (?, ?, 'text', 'Ada')",
        (pid, title),
    )
    con.execute("UPDATE delta_stats SET v = v + 1 WHERE k = 'n_papers'")
    if embedded:
        rec = base64.b64encode(np.uint32(seq).tobytes() + bytes(128)).decode()
        con.execute(
            "INSERT INTO delta_vec_pack VALUES (?, 1, ?, ?) ON CONFLICT (chunk)"
            " DO UPDATE SET n = n + 1, recs = recs || excluded.recs",
            (seq // 1024, MODEL, rec),
        )


def _pack_seqs(con: sqlite3.Connection) -> dict[int, list[int]]:
    out = {}
    for chunk, n, recs in con.execute("SELECT chunk, n, recs FROM delta_vec_pack"):
        raw = np.frombuffer(base64.b64decode(recs), np.uint8).reshape(n, 132)
        out[chunk] = raw[:, :4].copy().view("<u4").ravel().tolist()
    return out


def test_reads_the_embedded_prefix_across_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rpde_pipeline.weekly.delta.PAGE", 2)
    con, query = _db()
    for seq in (1, 2, 4, 5):
        _add(con, seq)
    _add(con, 6, embedded=False)
    _add(con, 7)  # embedded out of turn: must wait for paper 6
    d = read_delta(query, ["Mathematics", "Computer Science"], MODEL, DIM)
    assert [p.arxiv_id for p in d.papers] == [f"2612.{s:05}" for s in (1, 2, 4, 5)]
    assert d.vectors[:, 0].tolist() == [1, 2, 4, 5]
    assert d.max_id == BASE + 5
    p = d.papers[0]
    assert (p.field_name, p.is_oa, p.is_preprint) == ("Computer Science", True, True)
    assert p.oa_url == "https://arxiv.org/pdf/2612.00001"
    with pytest.raises(ValueError, match="embedded with"):
        read_delta(query, [], "another-model", DIM)


def test_nothing_new() -> None:
    con, query = _db()
    _add(con, 1, embedded=False)
    d = read_delta(query, [], MODEL, DIM)
    assert (d.papers, d.max_id, d.vectors.shape) == ([], 0, (0, DIM))


WHEN = "2026-12-27T03:00:00Z"


def _check_purged(con: sqlite3.Connection, query: Query, left: list[int]) -> None:
    """Only `left` remains, and the four places that know a paper agree."""
    assert [r["id"] - BASE for r in query("SELECT id FROM delta_papers ORDER BY id")] == left
    packed = [s for seqs in _pack_seqs(con).values() for s in seqs]
    embedded = query("SELECT id FROM delta_papers WHERE vec IS NOT NULL ORDER BY id")
    assert packed == [r["id"] - BASE for r in embedded]
    assert query("SELECT v FROM delta_stats WHERE k = 'n_papers'") == [{"v": len(left)}]
    found = query("SELECT rowid AS id FROM delta_fts WHERE delta_fts MATCH 'text' ORDER BY rowid")
    assert [r["id"] - BASE for r in found] == left
    query("INSERT INTO delta_fts (delta_fts, rank) VALUES ('integrity-check', 1)")


def _fill(con: sqlite3.Connection) -> None:
    for seq in (1022, 1023, 1024, 1025, 1026):
        _add(con, seq)
    _add(con, 1027, embedded=False)  # arrived while the merge ran


def test_purge_removes_exactly_the_merged_papers() -> None:
    con, query = _db()
    _fill(con)
    assert purge_papers(query, BASE + 1025, 7, WHEN) == 4
    _check_purged(con, query, [1026, 1027])
    # Again, with a paper that arrived since: it stays.
    _add(con, 1028)
    assert purge_papers(query, BASE + 1025, 7, WHEN) == 0
    _check_purged(con, query, [1026, 1027, 1028])
    assert query("SELECT * FROM compaction_log") == [
        {"index_version": 7, "max_delta_id": BASE + 1025, "deployed_at": WHEN}
    ]
    with pytest.raises(ValueError, match="already purged"):
        purge_papers(query, BASE + 1026, 7, WHEN)


@pytest.mark.parametrize("last", [1025, 1026])  # some of the last pack stays, or none
def test_a_purge_that_stops_anywhere_can_run_again(
    last: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(delta, "PURGE_BATCH", 2)
    left = [s for s in (1026, 1027, 1028) if s > last]
    stopped = 0
    for stop_after in range(100):
        con, query = _db()
        _fill(con)
        calls = 0

        def flaky(sql: str, query: Query = query, stop: int = stop_after) -> list[dict[str, Any]]:
            nonlocal calls
            if calls == stop:
                raise ConnectionError
            calls += 1
            return query(sql)

        try:
            purge_papers(flaky, BASE + last, 7, WHEN)
        except ConnectionError:
            stopped += 1
        else:
            break
        _add(con, 1028)  # the daily job carries on in between
        purge_papers(query, BASE + last, 7, WHEN)
        _check_purged(con, query, left)
    assert stopped > 10  # every statement was a stopping point once


def test_purge_of_a_whole_pack_and_bad_input() -> None:
    con, query = _db()
    _add(con, 5)
    purge_papers(query, BASE + 5, 1, WHEN)
    assert _pack_seqs(con) == {}
    for bad in ((5, 1, "x"), (BASE + 1, 0, "x"), (BASE + 1, 1, "x'; DROP")):
        with pytest.raises(ValueError, match=r"purge needs|bad deployed_at"):
            purge_statements(*bad)
    query("DROP TRIGGER delta_papers_fts_delete")
    with pytest.raises(RuntimeError, match="migrations"):
        purge_papers(query, BASE + 5, 2, WHEN)


def test_nothing_is_purged_unless_the_merged_index_is_live(tmp_path: Path) -> None:
    state = {"max_delta_id": BASE + 5, "existing": 100, "appended": 4}
    (tmp_path / "weekly.json").write_text(json.dumps(state), encoding="utf-8")
    for live in ((6, 104), (7, 100)):
        with pytest.raises(RuntimeError, match="nothing was removed"):
            run.purge(tmp_path, 7, live, None)


def _paper(**kw: Any) -> Paper:
    return Paper(**{"source": "openalex", "title": "T", "abstract": "a", "year": 2026} | kw)


def _merge(tmp: Path, old: list[Paper], new: list[Paper]) -> tuple[m.MergeResult, list[Paper]]:
    base, out = tmp / "base.parquet", tmp / "out.parquet"
    write_corpus(old, base)
    v = np.arange(len(new), dtype=np.float16)[:, None] * np.ones((1, 4), np.float16)
    r = m.merge_corpus(base, new, v, out)
    m.check_merge(base, out, r)
    return r, read_corpus(out)


def test_existing_papers_keep_their_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "BATCH_ROWS", 3)
    old = [_paper(title=f"Old {i}", doi=f"10.1/{i}", openalex_id=i + 1) for i in range(8)]
    new = [
        _paper(source="arxiv", title="Fresh one", arxiv_id="2612.1"),
        _paper(source="arxiv", title="Other text", abstract="b", doi="10.1/4", arxiv_id="2612.2"),
        _paper(source="arxiv", title="Fresh two", arxiv_id="2612.3"),
        _paper(source="arxiv", title="Fresh one again", arxiv_id="2612.1"),
    ]
    r, got = _merge(tmp_path, old, new)
    assert (r.n_old, r.appended, r.matched) == (8, 2, 1)
    assert [p.title for p in got] == [*(f"Old {i}" for i in range(8)), "Fresh one", "Fresh two"]
    assert got[4].arxiv_id == "2612.2"  # a gap was filled
    assert got[4].abstract == "a"  # the text its vector was computed from is kept
    assert r.vectors[:, 0].tolist() == [0, 2]


def test_title_match_needs_a_close_year(tmp_path: Path) -> None:
    old = [_paper(title=LONG, year=2025), _paper(title=LONG + " Revisited", year=2015)]
    new = [
        _paper(title=LONG.upper(), arxiv_id="1", year=2026),
        _paper(title=LONG + " Revisited", arxiv_id="2", year=2026),
    ]
    r, got = _merge(tmp_path, old, new)
    assert (r.appended, r.matched) == (1, 1)
    assert [p.arxiv_id for p in got] == ["1", "", "2"]


def test_an_id_of_another_paper_is_not_copied(tmp_path: Path) -> None:
    old = [_paper(title="A", doi="10.1/a"), _paper(title="B", arxiv_id="2612.9")]
    # A record that names both papers would give paper A the arXiv id of paper B.
    r, got = _merge(tmp_path, old, [_paper(title="A", doi="10.1/a", arxiv_id="2612.9", mag_id=3)])
    assert (r.appended, r.matched) == (0, 1)
    assert (got[0].arxiv_id, got[0].mag_id, got[1].arxiv_id) == ("", 3, "2612.9")


def test_the_gate_catches_a_moved_paper(tmp_path: Path) -> None:
    base, out = tmp_path / "base.parquet", tmp_path / "out.parquet"
    write_corpus([_paper(title="A"), _paper(title="B")], base)
    write_corpus([_paper(title="B"), _paper(title="A")], out)
    r = m.MergeResult(2, 0, 0, np.zeros((0, 4), np.float16))
    with pytest.raises(QualityGateError, match="title changed"):
        m.check_merge(base, out, r)


def test_append_vectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "BATCH_ROWS", 4)  # 7 = 4 + 3: the last block is short
    old = np.random.default_rng(0).random((7, 4)).astype(np.float16)
    new = np.ones((2, 4), np.float16)
    np.save(tmp_path / "a.npy", old)
    m.append_vectors(tmp_path / "a.npy", new, tmp_path / "b.npy")
    assert np.array_equal(np.load(tmp_path / "b.npy"), np.concatenate([old, new]))


def test_enrich_adds_references_but_keeps_the_text() -> None:
    class Works:
        def __init__(self) -> None:
            self.asked: list[str] = []

        def by_ids(self, key: str, ids: Iterable[str]) -> list[dict[str, Any]]:
            ids = list(ids)
            self.asked += ids
            if key == "openalex":
                return [{"id": f"https://openalex.org/{i}", "language": "en"} for i in ids]
            assert key == "doi"
            return [
                {
                    "id": "https://openalex.org/W77",
                    "doi": "https://doi.org/10.48550/arXiv.2612.00001",
                    "title": "Changed",
                    "referenced_works": ["https://openalex.org/W5"],
                    "authorships": [
                        {"author": {"id": "https://openalex.org/A9", "display_name": "Ada L."}}
                    ],
                }
            ]

    papers = [
        _paper(title="Mine", arxiv_id="2612.00001", authors=["Ada"]),
        _paper(arxiv_id="2612.00002"),
        _paper(doi="10.1/x"),
        _paper(openalex_id=8),
    ]
    works = Works()
    assert enrich(papers, works) == 2
    assert papers[3].language == "en"
    assert works.asked == ["W8", "10.48550/arxiv.2612.00001", "10.48550/arxiv.2612.00002"]
    p = papers[0]
    assert (p.title, p.openalex_id, p.references_oa) == ("Mine", 77, [5])
    assert (p.authors, p.author_ids) == (["Ada L."], [9])


def test_quality_gate_allows_small_changes_only() -> None:
    ref = {"R@20": 0.63, "nDCG@10": 0.46}
    assert failures({"R@20": 0.62, "nDCG@10": 0.47}, ref) == []
    assert len(failures({"R@20": 0.60, "nDCG@10": 0.47}, ref)) == 1


def test_intake_queues_papers_like_the_worker_does(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rpde_pipeline.weekly.intake.STATEMENT_BYTES", 900)
    con, query = _db()
    con.execute("UPDATE delta_stats SET v = 7 WHERE k = 'next_seq'")
    _add(con, 900)  # not this import's paper: neither counted nor indexed again
    papers = [
        _paper(
            title=f"It's title{i}", doi=f"10.1/{i % 5}", openalex_id=i + 1, authors=["Zoë O'Neil"]
        )
        for i in range(6)
    ]
    con.executescript(insert_sql(papers, ["Computer Science"]))
    rows = query("SELECT id, title, authors, field, source, vec FROM delta_papers ORDER BY id")
    assert [r["id"] - BASE for r in rows] == [7, 8, 9, 10, 11, 900]  # the sixth repeats a DOI
    assert (rows[0]["title"], rows[0]["authors"]) == ("It's title0", "Zoë O'Neil")
    assert (rows[0]["source"], rows[0]["vec"], rows[0]["field"]) == ("openalex", None, None)
    stats = {r["k"]: r["v"] for r in query("SELECT k, v FROM delta_stats")}
    assert (stats["n_papers"], stats["next_seq"]) == (6, 13)
    assert len(query("SELECT rowid FROM delta_fts WHERE delta_fts MATCH 'neil'")) == 5
    query("INSERT INTO delta_fts (delta_fts, rank) VALUES ('integrity-check', 1)")


def test_intake_skips_papers_the_corpus_has(tmp_path: Path) -> None:
    write_corpus([_paper(title=LONG, year=2026), _paper(doi="10.1/a")], tmp_path / "c.parquet")
    found = [_paper(title=LONG), _paper(title="New", doi="10.1/b"), _paper(doi="10.1/a")]
    assert [p.title for p in unknown(found, tmp_path / "c.parquet")] == ["New"]
