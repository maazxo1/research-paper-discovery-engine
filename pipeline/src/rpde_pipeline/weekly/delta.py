"""The new papers in D1 (`delta_papers`): reading them, and removing them once they are live.

Papers are embedded oldest first, so the rows before the first one without a vector are a
complete prefix. Only that prefix is merged; the purge removes exactly it, by its last id. A
paper that is stored or embedded while the merge runs is therefore never lost.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rpde_pipeline.config import REPO
from rpde_pipeline.normalize import Paper

F16 = npt.NDArray[np.float16]
Row = dict[str, Any]
#: Runs SQL, returns the rows of its last statement.
Query = Callable[[str], list[Row]]
#: Runs a file of SQL statements as one import.
Execute = Callable[[Path], None]

DB = "rpde-db"
DELTA_ID_BASE = 2**31
PAGE = 500  # about 2.5 MB of JSON
PACK_IDS = 1024
RECORD_CHARS = 176  # one paper in delta_vec_pack (doc 04 §13)
FLAG_OA, FLAG_RETRACTED = 1, 2
PURGE_BATCH = 500  # papers per delete statement
TRIGGER = "delta_papers_fts_delete"  # migration 0006

COLUMNS = (
    "id, openalex_id, doi, arxiv_id, title, abstract, authors_json, venue_name, year, pub_date,"
    " field, flags, source, embed_model, vec"
)


@dataclass(frozen=True)
class Delta:
    papers: list[Paper]
    vectors: F16
    max_id: int  # last merged id; 0 when there is nothing to merge


def _wrangler(args: Sequence[str], persist_to: Path | None) -> str:
    """`wrangler d1 execute` on the live database, or on a local copy for rehearsals."""
    exe = shutil.which("pnpm")
    if exe is None:
        raise RuntimeError("pnpm is not on PATH")
    cmd = [exe, "--filter", "@rpde/worker", "exec", "wrangler", "d1", "execute", DB, "--json"]
    cmd += ["--remote"] if persist_to is None else ["--local", "--persist-to", str(persist_to)]
    r = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [*cmd, *args], cwd=REPO, capture_output=True, encoding="utf-8"
    )
    if r.returncode != 0:
        message = r.stdout.strip() or r.stderr.strip()
        raise RuntimeError(f"wrangler d1 failed: {message[:800]}")
    return r.stdout


def d1_query(local: Path | None) -> Query:
    def run(sql: str) -> list[Row]:
        stdout = _wrangler(["--command", " ".join(sql.split())], local)
        out = json.loads(stdout[stdout.index("[") :])
        if not all(s.get("success") for s in out):
            raise RuntimeError("wrangler d1: a statement failed")
        return list(out[-1].get("results") or [])

    return run


def d1_execute(local: Path | None) -> Execute:
    def run(path: Path) -> None:
        # --yes: a remote import asks for confirmation because the database pauses meanwhile.
        _wrangler(["--yes", "--file", str(path.resolve())], local)

    return run


def _vector(row: Row, dim: int) -> F16:
    v = np.frombuffer(base64.b64decode(row["vec"], validate=True), dtype="<f2")
    if len(v) != dim or not np.isfinite(v).all():
        raise ValueError(f"delta paper {row['id']}: bad vector")
    return v.astype(np.float16)


def to_paper(row: Row, fields: Sequence[str]) -> Paper:
    """`fields` is the field dictionary of the live index, which numbers the `field` column."""
    arxiv = row["arxiv_id"] or ""
    flags, at = int(row["flags"]), row["field"]
    from_arxiv = row["source"] == "arxiv"
    return Paper(
        source=row["source"],
        openalex_id=int(row["openalex_id"] or 0),
        title=row["title"],
        abstract=row["abstract"] or "",
        year=int(row["year"] or 0),
        pub_date=row["pub_date"] or "",
        authors=list(json.loads(row["authors_json"])),
        venue=row["venue_name"] or "",
        doi=row["doi"] or "",
        arxiv_id=arxiv,
        language="en",
        work_type="preprint" if from_arxiv else "",
        field_name=fields[at] if at is not None and 0 <= at < len(fields) else "",
        is_oa=bool(flags & FLAG_OA),
        oa_url=f"https://arxiv.org/pdf/{arxiv}" if arxiv else "",
        is_retracted=bool(flags & FLAG_RETRACTED),
    )


def read_delta(query: Query, fields: Sequence[str], model: str, dim: int) -> Delta:
    first = query("SELECT min(id) AS id FROM delta_papers WHERE vec IS NULL")
    end = first[0]["id"] if first and first[0]["id"] is not None else 2**53
    papers: list[Paper] = []
    vectors: list[F16] = []
    last = 0
    while True:
        rows = query(
            f"SELECT {COLUMNS} FROM delta_papers WHERE id > {last} AND id < {end}"
            f" ORDER BY id LIMIT {PAGE}"
        )
        for r in rows:
            if r["embed_model"] != model:
                raise ValueError(f"delta paper {r['id']} was embedded with {r['embed_model']}")
            papers.append(to_paper(r, fields))
            vectors.append(_vector(r, dim))
            last = int(r["id"])
        if len(rows) < PAGE:
            break
    x = np.stack(vectors) if vectors else np.zeros((0, dim), np.float16)
    return Delta(papers, x, last)


def purge_statements(max_id: int, index_version: int, deployed_at: str) -> list[str]:
    """What must happen before the merged papers are deleted. Each statement is all or nothing,
    and running it again changes nothing, so a purge that stopped anywhere can start over.

    Provisional ids are never reused, so "id <= max_id" names the merged papers for ever.
    """
    if max_id < DELTA_ID_BASE or index_version < 1:
        raise ValueError("purge needs a delta id and an index version")
    if not all(c.isalnum() or c in "-:.+" for c in deployed_at):
        raise ValueError("bad deployed_at")
    chunk = (max_id - DELTA_ID_BASE) // PACK_IDS
    end = DELTA_ID_BASE + (chunk + 1) * PACK_IDS
    # Counted from the papers that stay, not from those that go: the answer is the same
    # before, during and after the deletes.
    keep = (
        f"(SELECT count(*) FROM delta_papers WHERE id > {max_id} AND id < {end}"
        " AND vec IS NOT NULL)"
    )
    return [
        "INSERT INTO compaction_log (index_version, max_delta_id, deployed_at)"
        f" VALUES ({index_version}, {max_id}, '{deployed_at}') ON CONFLICT DO NOTHING",
        f"DELETE FROM delta_vec_pack WHERE chunk < {chunk} OR (chunk = {chunk} AND {keep} = 0)",
        # Records are appended oldest first, so the papers that stay are at the end.
        f"UPDATE delta_vec_pack SET recs = substr(recs, -{RECORD_CHARS} * {keep}), n = {keep}"
        f" WHERE chunk = {chunk} AND n > {keep}",
    ]


def delete_batch(max_id: int) -> str:
    """Deletes the oldest merged papers. A trigger clears their text-index entries with them."""
    return (
        "DELETE FROM delta_papers WHERE id IN (SELECT id FROM delta_papers"
        f" WHERE id <= {max_id} ORDER BY id LIMIT {PURGE_BATCH})"
    )


def purge_papers(query: Query, max_id: int, index_version: int, deployed_at: str) -> int:
    """Removes the merged papers once their index is live. Returns how many this call removed."""
    steps = purge_statements(max_id, index_version, deployed_at)
    if not query(f"SELECT name FROM sqlite_master WHERE type = 'trigger' AND name = '{TRIGGER}'"):
        raise RuntimeError("apply the D1 migrations first: the delete trigger is missing")
    logged = query(
        f"SELECT max_delta_id AS id FROM compaction_log WHERE index_version = {index_version}"
    )
    if logged and logged[0]["id"] != max_id:
        raise ValueError(f"index v{index_version} was already purged up to {logged[0]['id']}")
    waiting = f"SELECT count(*) AS n FROM delta_papers WHERE id <= {max_id}"
    before = left = int(query(waiting)[0]["n"])
    for sql in steps:
        query(sql)
    while left:
        query(delete_batch(max_id))
        now = int(query(waiting)[0]["n"])
        if now >= left:
            raise RuntimeError(f"purge: {now} merged papers cannot be deleted")
        left = now
    query("UPDATE delta_stats SET v = (SELECT count(*) FROM delta_papers) WHERE k = 'n_papers'")
    return before
