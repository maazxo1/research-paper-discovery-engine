"""OpenAlex metadata for papers that came from arXiv: references, ids, subfield, citations.

arXiv has none of these. A paper OpenAlex does not know yet is merged without them.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any, Protocol

from rpde_pipeline.config import AS_OF_YEAR
from rpde_pipeline.dedup import merge_into
from rpde_pipeline.normalize import Paper, from_openalex

log = logging.getLogger(__name__)


class Works(Protocol):
    def by_ids(self, key: str, ids: Iterable[str]) -> Iterable[dict[str, Any]]: ...


def enrich(papers: Sequence[Paper], works: Works) -> int:
    """Fill in OpenAlex metadata by arXiv DOI. Title and abstract stay arXiv's: the vector was
    computed from them. Returns the number of papers found."""
    by_doi = {f"10.48550/arxiv.{p.arxiv_id}": p for p in papers if p.arxiv_id and not p.openalex_id}
    found = 0
    for w in works.by_ids("doi", sorted(by_doi)):
        oa = from_openalex(w, AS_OF_YEAR)
        p = by_doi.pop(oa.doi, None)
        if p is None:
            continue
        merge_into(p, oa)
        if oa.authors:
            p.authors, p.author_ids = oa.authors, oa.author_ids
        found += 1
    log.info("OpenAlex knows %d of the new arXiv papers, not yet %d", found, len(by_doi))
    return found
