"""Copies the measurements the report uses from the local build output into docs/results/, where
they are versioned, and records the plans SQLite chooses for the Worker's main D1 queries.

    python report/collect.py            (needs out/full; only the standard library)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "out" / "full"
RESULTS = REPO / "docs" / "results"

# The statements as the Worker sends them (apps/worker/src), with the column lists shortened.
QUERIES = {
    "Keyword search over new papers": """
        SELECT p.id, p.title FROM delta_fts JOIN delta_papers p ON p.id = delta_fts.rowid
        WHERE delta_fts MATCH ?1 AND (?2 IS NULL OR p.year >= ?2)
        ORDER BY bm25(delta_fts, 3.0, 1.0, 0.5) LIMIT 50""",
    "Cards of the nearest new papers": """
        SELECT p.id, p.title FROM delta_papers p
        WHERE p.id IN (SELECT value FROM json_each(?1)) AND (?2 IS NULL OR p.year >= ?2)""",
    "Next papers to embed": """
        SELECT id, title, abstract FROM delta_papers WHERE vec IS NULL ORDER BY id LIMIT 8""",
    "Is this arXiv paper known?": """
        SELECT arxiv_id FROM delta_papers
        WHERE arxiv_id IN (SELECT value FROM json_each(?1))""",
    "Cached query vector": "SELECT vec FROM query_embed_cache WHERE key = ?1 AND created > ?2",
}


def query_plans() -> dict[str, list[str]]:
    db = sqlite3.connect(":memory:")
    for f in sorted((REPO / "apps/worker/migrations").glob("*.sql")):
        db.executescript(f.read_text(encoding="utf-8"))
    out = {}
    for name, sql in QUERIES.items():
        params = ["graph", None][: 2 if "?2" in sql else 1 if "?1" in sql else 0]
        out[name] = [row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql, params)]
    return out


def write(name: str, data: Any) -> None:
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    (RESULTS / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


def read(path: str) -> Any:
    return json.loads((OUT / path).read_text(encoding="utf-8"))


def main() -> None:
    write("index-1m-build", read("build-report.json"))
    write("ranker-gate", read("ltr/confirm-gate.json"))
    write("rerank-gate", read("rerank/report.json"))
    behaviour = read("behaviour/report.json")
    for kind in behaviour["kinds"].values():
        kind.pop("failures", None)
    write("behaviour-1m", behaviour)
    write("query-plans", {"sqlite": sqlite3.sqlite_version, "plans": query_plans()})


if __name__ == "__main__":
    main()
