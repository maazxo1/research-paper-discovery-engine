"""Assemble the ~100k-paper sample corpus (plan step 1.4).

1. LitSearch's 64k papers (gold text for the evaluation), enriched with OpenAlex metadata
   found by MAG id, then DOI.
2. Extra computer-science papers from OpenAlex: half the most cited, half a seeded random
   sample, so the index has realistic head and tail papers.
3. Deduplicate (LitSearch first), keep papers with a title, write `corpus.parquet`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import asdict, fields
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from rpde_pipeline.config import RAW_LITSEARCH, SAMPLE
from rpde_pipeline.dedup import deduplicate, merge_into
from rpde_pipeline.normalize import (
    Paper,
    clean_text,
    from_openalex,
    norm_arxiv,
    norm_doi,
)
from rpde_pipeline.sources.openalex import OpenAlexClient

log = logging.getLogger(__name__)

AS_OF_YEAR = 2026
CS_FILTER = (
    "primary_topic.field.id:17,has_abstract:true,publication_year:2015-2026,"
    "cited_by_count:>4,language:en"
)
EXTRA_TOP_CITED = 20_000
EXTRA_RANDOM_SEEDS = (1, 2)  # 10,000 each


def load_litsearch(raw: Path = RAW_LITSEARCH) -> list[Paper]:
    """LitSearch corpus joined with its S2ORC external ids, in corpusid order."""
    con = duckdb.connect()
    rows = con.execute(
        f"""
        SELECT c.corpusid, c.title, c.abstract, c.citations, e.doi, e.arxiv, e.mag, e.year
        FROM read_parquet('{(raw / "corpus.parquet").as_posix()}') c
        LEFT JOIN read_parquet('{(raw / "externalids.parquet").as_posix()}') e USING (corpusid)
        ORDER BY c.corpusid
        """
    ).fetchall()
    papers = []
    for corpusid, title, abstract, citations, doi, arxiv, mag, year in rows:
        papers.append(
            Paper(
                source="litsearch",
                s2_corpus_id=int(corpusid),
                title=clean_text(title),
                abstract=clean_text(abstract),
                year=int(year or 0),
                doi=norm_doi(doi),
                arxiv_id=norm_arxiv(arxiv),
                mag_id=int(mag) if mag and str(mag).isdigit() else 0,
                references_s2=sorted({int(c) for c in (citations or [])}),
            )
        )
    return papers


def _safe_doi(doi: str) -> bool:
    # Characters that would break an OpenAlex OR-filter.
    return bool(doi) and not any(ch in doi for ch in ",|&")


def enrich_litsearch(papers: list[Paper], client: OpenAlexClient) -> int:
    """Merge OpenAlex metadata into LitSearch papers (by MAG, then DOI). Returns matches."""
    by_mag = {p.mag_id: p for p in papers if p.mag_id}
    matched: set[int] = set()
    for w in client.by_ids("mag", (str(m) for m in sorted(by_mag))):
        oa = from_openalex(w, AS_OF_YEAR)
        p = by_mag.get(oa.mag_id)
        if p is not None and id(p) not in matched:
            _enrich(p, oa)
            matched.add(id(p))
    by_doi = {p.doi: p for p in papers if id(p) not in matched and _safe_doi(p.doi)}
    for w in client.by_ids("doi", sorted(by_doi)):
        oa = from_openalex(w, AS_OF_YEAR)
        p = by_doi.get(oa.doi)
        if p is not None and id(p) not in matched:
            _enrich(p, oa)
            matched.add(id(p))
    return len(matched)


def _enrich(p: Paper, oa: Paper) -> None:
    """LitSearch keeps its own title/abstract; OpenAlex fills metadata and references."""
    title, abstract = p.title, p.abstract
    merge_into(p, oa)
    p.openalex_id = oa.openalex_id
    p.title = title or oa.title
    p.abstract = abstract or oa.abstract
    # OpenAlex metadata is more complete than S2ORC's for these fields.
    for name in ("year", "pub_date", "venue", "field_name", "subfield_name", "work_type"):
        value = getattr(oa, name)
        if value:
            setattr(p, name, value)
    p.authors, p.author_ids = oa.authors, oa.author_ids
    p.cited_by, p.cites_last_2y = oa.cited_by, oa.cites_last_2y
    p.is_oa, p.oa_url, p.is_retracted = oa.is_oa, oa.oa_url, oa.is_retracted
    p.language = oa.language


def fetch_extra(client: OpenAlexClient) -> list[Paper]:
    """Most-cited plus random computer-science papers from OpenAlex."""
    works: list[Paper] = []
    for w in client.iter_filter(CS_FILTER, sort="cited_by_count:desc", limit=EXTRA_TOP_CITED):
        works.append(from_openalex(w, AS_OF_YEAR))
    for seed in EXTRA_RANDOM_SEEDS:
        for w in client.sample(CS_FILTER, 10_000, seed):
            works.append(from_openalex(w, AS_OF_YEAR))
    return works


SCHEMA = pa.schema(
    [
        (
            f.name,
            pa.list_(pa.int64())
            if f.name in ("author_ids", "references_oa", "references_s2", "s2_aliases")
            else pa.list_(pa.string())
            if f.name == "authors"
            else pa.bool_()
            if f.type in ("bool", bool)
            else pa.int64()
            if f.type in ("int", int)
            else pa.string(),
        )
        for f in fields(Paper)
    ]
)


def write_corpus(papers: Iterable[Paper], path: Path) -> int:
    rows = [asdict(p) for p in papers]
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return int(table.num_rows)


def read_corpus(path: Path) -> list[Paper]:
    return [Paper(**row) for row in pq.read_table(path).to_pylist()]


def build(client: OpenAlexClient, out: Path = SAMPLE) -> Path:
    lit = load_litsearch()
    log.info("litsearch papers: %d", len(lit))
    matched = enrich_litsearch(lit, client)
    log.info("litsearch matched in OpenAlex: %d (%.1f%%)", matched, 100 * matched / len(lit))
    extra = fetch_extra(client)
    log.info("openalex extra fetched: %d", len(extra))
    papers, removed = deduplicate([*lit, *extra])
    papers = [p for p in papers if p.title]
    log.info("after dedup: %d papers (%d duplicates merged)", len(papers), removed)
    path = out / "corpus.parquet"
    write_corpus(papers, path)
    log.info("requests: %d made, %d from cache", client.requests_made, client.cache_hits)
    return path
