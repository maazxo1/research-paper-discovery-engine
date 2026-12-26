"""OpenAlex metadata for the new papers: references, author ids, subfield, citations.

arXiv has none of these, and D1 does not keep them. An arXiv paper OpenAlex does not know yet
is merged without them.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from itertools import chain
from typing import Any, Protocol

from rpde_pipeline.config import AS_OF_YEAR
from rpde_pipeline.dedup import merge_into
from rpde_pipeline.normalize import Paper, from_openalex

log = logging.getLogger(__name__)


class Works(Protocol):
    def by_ids(self, key: str, ids: Iterable[str]) -> Iterable[dict[str, Any]]: ...


def enrich(papers: Sequence[Paper], works: Works) -> int:
    """Fill in OpenAlex metadata, found by OpenAlex id or arXiv DOI. Title and abstract stay as
    they are: the vector was computed from them. Returns the number of papers found."""
    by_id = {p.openalex_id: p for p in papers if p.openalex_id}
    by_doi = {f"10.48550/arxiv.{p.arxiv_id}": p for p in papers if p.arxiv_id and not p.openalex_id}
    total = len(by_id) + len(by_doi)
    found = 0
    answers = chain(
        works.by_ids("openalex", (f"W{i}" for i in sorted(by_id))),
        works.by_ids("doi", sorted(by_doi)),
    )
    for w in answers:
        oa = from_openalex(w, AS_OF_YEAR)
        p = by_id.pop(oa.openalex_id, None) or by_doi.pop(oa.doi, None)
        if p is None:
            continue
        merge_into(p, oa)
        if oa.authors:
            p.authors, p.author_ids = oa.authors, oa.author_ids
        found += 1
    log.info("OpenAlex metadata found for %d of %d new papers", found, total)
    return found
