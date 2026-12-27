"""Retraction Watch (Crossref, updated on working days): which DOIs are retracted now.

The list is applied when an index is built, not written into the corpus: papers are retracted
years after they were merged, and some retractions are withdrawn again.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.compute as pc

from rpde_pipeline.config import DATA
from rpde_pipeline.durable import replace_durably
from rpde_pipeline.normalize import norm_doi

URL = "https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv"
PATH = DATA / "raw" / "retraction-watch" / "retraction_watch.csv"
MIN_RETRACTIONS = 50_000  # 63,428 on 2026-12-26; fewer means a broken download


def _date(s: str) -> datetime:
    try:
        return datetime.strptime(s.split(" ")[0], "%m/%d/%Y")
    except ValueError:
        return datetime.min


def retracted_dois(path: Path) -> set[str]:
    """DOIs whose latest retraction or reinstatement notice is a retraction. Corrections and
    expressions of concern do not count."""
    latest: dict[str, tuple[datetime, bool]] = {}
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            doi, nature = norm_doi(r["OriginalPaperDOI"]), r["RetractionNature"]
            if doi.startswith("10.") and nature in ("Retraction", "Reinstatement"):
                notice = (_date(r["RetractionDate"]), nature == "Retraction")
                latest[doi] = max(latest.get(doi, notice), notice)
    return {doi for doi, (_, retracted) in latest.items() if retracted}


def download(dest: Path = PATH) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with httpx.stream("GET", URL, follow_redirects=True, timeout=120) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(1 << 20):
                f.write(chunk)
    n = len(retracted_dois(tmp))
    if n < MIN_RETRACTIONS:
        raise RuntimeError(f"Retraction Watch: only {n} retractions, expected {MIN_RETRACTIONS}")
    replace_durably(tmp, dest)
    return n


def mark(corpus: pa.Table, dois: set[str]) -> pa.Table:
    """`is_retracted` as OpenAlex says or the list says. Needs the `doi` column."""
    listed = pc.is_in(corpus["doi"], value_set=pa.array(sorted(dois), pa.string()))
    at = corpus.schema.get_field_index("is_retracted")
    return corpus.set_column(at, "is_retracted", pc.or_(corpus["is_retracted"], listed))
