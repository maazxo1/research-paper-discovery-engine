"""The steps of the weekly merge that touch D1. Between them, `rpde weekly index`, the index
builder, the quality checks and the deploy run; the purge comes last."""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any

import httpx

from rpde_pipeline.config import RAW_OPENALEX
from rpde_pipeline.embed import EMBEDDER, check_tag, paper_tag, write_tag
from rpde_pipeline.sources.openalex import OpenAlexClient
from rpde_pipeline.weekly import delta as d1
from rpde_pipeline.weekly import intake as journals
from rpde_pipeline.weekly.enrich import enrich as enrich_papers
from rpde_pipeline.weekly.merge import append_vectors, check_merge, merge_corpus

log = logging.getLogger(__name__)
STATE = "weekly.json"


def _openalex() -> OpenAlexClient:
    """OpenAlex learns about papers daily, so answers are only reused on the same day."""
    return OpenAlexClient(RAW_OPENALEX / f"weekly-{dt.date.today():%Y%m%d}", max_requests=500)


def merge(base: Path, out: Path, local: Path | None, enrich: bool = True) -> dict[str, Any]:
    """New papers of D1 + the pipeline output `base` of the live index → corpus and vectors in
    `out`. What the purge may remove later is recorded in `out/weekly.json`."""
    if base.resolve() == out.resolve():
        raise ValueError("--out must not be --base: the live corpus is kept for a rollback")
    tag = paper_tag()
    check_tag(base / "vectors.f16.npy", tag)
    fields = json.loads((base / "meta.json").read_text(encoding="utf-8"))["fields"]
    query = d1.d1_query(local)
    new = d1.read_delta(query, fields, EMBEDDER.workers_ai, EMBEDDER.dim)
    log.info("%d embedded new papers in D1", len(new.papers))
    found = 0
    if enrich and new.papers:
        client = _openalex()
        try:
            found = enrich_papers(new.papers, client)
        finally:
            client.close()
    out.mkdir(parents=True, exist_ok=True)
    result = merge_corpus(base / "corpus.parquet", new.papers, new.vectors, out / "corpus.parquet")
    check_merge(base / "corpus.parquet", out / "corpus.parquet", result)
    append_vectors(base / "vectors.f16.npy", result.vectors, out / "vectors.f16.npy")
    write_tag(out / "vectors.f16.npy", tag)
    state = {
        "max_delta_id": new.max_id,
        "read": len(new.papers),
        "enriched": found,
        "existing": result.n_old,
        "appended": result.appended,
        "already_known": result.matched,
    }
    (out / STATE).write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    return state


def live_index(site: str) -> tuple[int, int]:
    """Version and paper count of the index that `site` serves."""
    r = httpx.get(
        f"{site.rstrip('/')}/v1/health", timeout=30, headers={"Cache-Control": "no-cache"}
    )
    r.raise_for_status()
    health = r.json()
    return int(health["index_version"]), int(health["index_docs"])


def purge(out: Path, index_version: int, live: tuple[int, int] | None, local: Path | None) -> Any:
    """Safe to run again after it stopped anywhere. `live` is what the site serves now: papers
    are only removed from D1 when the index that holds them is the one visitors search."""
    state = json.loads((out / STATE).read_text(encoding="utf-8"))
    expected = (index_version, int(state["existing"]) + int(state["appended"]))
    if live is not None and live != expected:
        raise RuntimeError(
            f"the site serves index v{live[0]} with {live[1]} papers, not v{expected[0]} with"
            f" {expected[1]}: nothing was removed"
        )
    max_id = int(state["max_delta_id"])
    if max_id == 0:
        return {"purged": 0}
    query = d1.d1_query(local)
    now = f"{dt.datetime.now(dt.UTC):%Y-%m-%dT%H:%M:%SZ}"
    purged = d1.purge_papers(query, max_id, index_version, now)
    left = query("SELECT count(*) AS n FROM delta_papers")[0]["n"]
    return {"purged": purged, "left": left}


def intake(out: Path, local: Path | None) -> dict[str, Any]:
    """Queue recent journal and conference papers that the live index (`out`) does not have."""
    fields = json.loads((out / "meta.json").read_text(encoding="utf-8"))["fields"]
    client = _openalex()
    try:
        found = journals.fetch(client, dt.date.today())
    finally:
        client.close()
    new = journals.unknown(found, out / "corpus.parquet")
    if new:
        path = out / "intake.sql"
        path.write_text(journals.insert_sql(new, fields), encoding="utf-8", newline="\n")
        d1.d1_execute(local)(path)
    waiting = d1.d1_query(local)("SELECT count(*) AS n FROM delta_papers")[0]["n"]
    return {"found": len(found), "new": len(new), "waiting": waiting}
