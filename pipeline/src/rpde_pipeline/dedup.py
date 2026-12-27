"""Duplicate detection across sources (doc 05 §4.2).

Two records are the same paper when they share an OpenAlex id, DOI, arXiv id or MAG id, or
when their normalised titles match and their years differ by at most one (a preprint and
its published version). The earlier record wins (callers put LitSearch first: its text is
what the gold relevance labels were made on); later duplicates are merged into it.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from rpde_pipeline.normalize import Paper

NON_ALNUM = re.compile(r"[^0-9a-z]+")
MIN_TITLE_KEY = 20  # shorter titles ("Introduction", "Editorial") are too ambiguous


def title_key(title: str) -> str:
    """Casefolded, accent-free, alphanumeric-only title used for fuzzy duplicate matching."""
    t = unicodedata.normalize("NFKD", title.casefold())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return NON_ALNUM.sub("", t)


def _id_keys(p: Paper) -> list[str]:
    keys = []
    if p.openalex_id:
        keys.append(f"oa:{p.openalex_id}")
    if p.doi:
        keys.append(f"doi:{p.doi}")
    if p.arxiv_id:
        keys.append(f"arxiv:{p.arxiv_id}")
    if p.mag_id:
        keys.append(f"mag:{p.mag_id}")
    return keys


def merge_into(keep: Paper, dup: Paper) -> None:
    """Fill gaps in `keep` from `dup`; never overwrite what `keep` already has. The S2 ids
    `keep` does not take over are kept as aliases, so labels on either record still resolve."""
    aliases = {*keep.s2_aliases, *dup.s2_aliases}
    if dup.s2_corpus_id and keep.s2_corpus_id and dup.s2_corpus_id != keep.s2_corpus_id:
        aliases.add(dup.s2_corpus_id)
    keep.s2_aliases = sorted(aliases - {keep.s2_corpus_id or dup.s2_corpus_id})
    for name in ("openalex_id", "s2_corpus_id", "year", "mag_id", "cited_by", "cites_last_2y"):
        if not getattr(keep, name):
            setattr(keep, name, getattr(dup, name))
    for name in (
        "abstract",
        "pub_date",
        "venue",
        "doi",
        "arxiv_id",
        "language",
        "work_type",
        "oa_url",
    ):
        if not getattr(keep, name):
            setattr(keep, name, getattr(dup, name))
    # A subfield belongs to one field, so the two are taken together. arXiv gives only a field,
    # which another source's topic replaces: "Mathematics" with its "Artificial Intelligence"
    # would be neither source's answer.
    if dup.subfield_name and not keep.subfield_name:
        keep.field_name, keep.subfield_name = dup.field_name, dup.subfield_name
    elif not keep.field_name:
        keep.field_name = dup.field_name
    if not keep.authors:
        keep.authors, keep.author_ids = list(dup.authors), list(dup.author_ids)
    keep.is_oa = keep.is_oa or dup.is_oa
    keep.is_retracted = keep.is_retracted or dup.is_retracted
    keep.references_oa = sorted(set(keep.references_oa) | set(dup.references_oa))
    keep.references_s2 = sorted(set(keep.references_s2) | set(dup.references_s2))


def deduplicate(papers: Sequence[Paper]) -> tuple[list[Paper], int]:
    """Return the unique papers (first occurrence wins, duplicates merged) and the count removed."""
    by_id: dict[str, int] = {}
    by_title: dict[str, list[int]] = {}
    out: list[Paper] = []
    removed = 0
    for p in papers:
        hit = next((by_id[k] for k in _id_keys(p) if k in by_id), None)
        tk = title_key(p.title)
        if hit is None and len(tk) >= MIN_TITLE_KEY:
            for i in by_title.get(tk, []):
                y = out[i].year
                if not y or not p.year or abs(y - p.year) <= 1:
                    hit = i
                    break
        if hit is None:
            hit = len(out)
            out.append(p)
        else:
            merge_into(out[hit], p)
            removed += 1
        kept = out[hit]
        for k in _id_keys(kept):
            by_id.setdefault(k, hit)
        if len(tk) >= MIN_TITLE_KEY:
            bucket = by_title.setdefault(tk, [])
            if hit not in bucket:
                bucket.append(hit)
    return out, removed
