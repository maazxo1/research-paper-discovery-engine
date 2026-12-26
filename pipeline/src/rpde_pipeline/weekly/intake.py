"""Recent papers from other publishers, queued in D1 (ADR-042).

arXiv is swept daily by the Worker. Journals and conferences are read here once a week through
OpenAlex's free `from_publication_date` filter, and stored next to the arXiv papers: they are
searchable by keyword at once, the Worker embeds them within its daily budget, and the next
weekly merge moves them into the index.

Only sources on OpenAlex's core list count. Without that filter most recent computer-science
"works" are software and data deposits (54,676 in the first half of December 2026; 5,761 with it).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from rpde_pipeline.config import AS_OF_YEAR
from rpde_pipeline.normalize import Paper, from_openalex
from rpde_pipeline.sources.openalex import OpenAlexClient
from rpde_pipeline.weekly.delta import DELTA_ID_BASE, FLAG_OA, FLAG_RETRACTED
from rpde_pipeline.weekly.merge import find_rows

log = logging.getLogger(__name__)

#: Publishers' records reach OpenAlex weeks late, so each run looks this far back.
LOOKBACK_DAYS = 35
#: Keeps a Sunday (purge and intake) under D1's 100,000 row writes a day, and the embedding
#: queue short: arXiv papers stored later wait behind these.
MAX_PAPERS = 5_000
FILTER = (
    "primary_topic.field.id:17,has_abstract:true,language:en,"
    "type:article|conference-paper|review,primary_location.source.type:journal|conference,"
    "primary_location.source.is_core:true"
)
#: D1 accepts statements up to 100 KB.
STATEMENT_BYTES = 80_000


def fetch(client: OpenAlexClient, today: dt.date) -> list[Paper]:
    since = today - dt.timedelta(days=LOOKBACK_DAYS)
    dates = f"from_publication_date:{since},to_publication_date:{today}"
    works = client.iter_filter(f"{FILTER},{dates}", sort="publication_date:desc")
    papers = [from_openalex(w, AS_OF_YEAR) for w in works]
    return [p for p in papers if p.title and p.abstract]


def unknown(papers: Sequence[Paper], corpus: Path) -> list[Paper]:
    """The papers that are not in the corpus, newest first."""
    rows = find_rows(corpus, papers)
    return [p for p, row in zip(papers, rows, strict=True) if row is None][:MAX_PAPERS]


def _row(p: Paper, fields: Sequence[str]) -> dict[str, Any]:
    return {
        "oa": p.openalex_id or None,
        "doi": p.doi or None,
        "arxiv": p.arxiv_id or None,
        "title": p.title,
        "abstract": p.abstract,
        "names": " ".join(p.authors),
        "authors": json.dumps(p.authors, ensure_ascii=False),
        "venue": p.venue or None,
        "year": p.year or None,
        "date": p.pub_date or None,
        "field": fields.index(p.field_name) if p.field_name in fields else None,
        "flags": FLAG_OA * p.is_oa | FLAG_RETRACTED * p.is_retracted,
    }


def _batches(rows: Sequence[dict[str, Any]]) -> Iterator[list[str]]:
    batch: list[str] = []
    size = 0
    for row in rows:
        text = json.dumps(row, ensure_ascii=False).replace("\x00", "").replace("'", "''")
        n = len(text.encode()) + 1
        if n > STATEMENT_BYTES:
            continue
        if batch and size + n > STATEMENT_BYTES:
            yield batch
            batch, size = [], 0
        batch.append(text)
        size += n
    if batch:
        yield batch


def insert_sql(papers: Sequence[Paper], fields: Sequence[str]) -> str:
    """Stores the papers the way the Worker's harvest does (`ingest/harvest.ts`): rows, text
    index and counters. A paper whose DOI or arXiv id is already queued is skipped."""
    first = f"({DELTA_ID_BASE} + (SELECT v FROM delta_stats WHERE k = 'next_seq'))"
    out: list[str] = []
    for batch in _batches([_row(p, fields) for p in papers]):
        mine = f"id >= {first} AND id < {first} + {len(batch)}"
        out += [
            "INSERT OR IGNORE INTO delta_papers (id, openalex_id, doi, arxiv_id, title, abstract,"
            " authors, authors_json, venue_name, year, pub_date, field, flags, source,"
            f" source_updated_at) SELECT {first} + key, value->>'oa', value->>'doi',"
            " value->>'arxiv', value->>'title', value->>'abstract', value->>'names',"
            " value->>'authors', value->>'venue', value->>'year', value->>'date',"
            " value->>'field', value->>'flags', 'openalex', coalesce(value->>'date', '')"
            f" FROM json_each('[{','.join(batch)}]');",
            "INSERT INTO delta_fts (rowid, title, abstract, authors)"
            f" SELECT id, title, abstract, authors FROM delta_papers WHERE {mine};",
            "UPDATE delta_stats SET v = v + (SELECT count(*) FROM delta_papers"
            f" WHERE {mine}) WHERE k = 'n_papers';",
            f"UPDATE delta_stats SET v = v + {len(batch)} WHERE k = 'next_seq';",
        ]
    return "\n".join(out) + "\n"
