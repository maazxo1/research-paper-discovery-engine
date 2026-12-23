"""Normalisation into one paper record (doc 05 §4).

Text is cleaned the same way for every source: HTML/JATS tags and entities removed,
whitespace collapsed, NFC. Ids are normalised the way `@rpde/index-format` `idKey` keys
them (lowercase DOI without resolver prefix, arXiv id without version).
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

TAG = re.compile(r"<[^>]{1,200}>")
SPACE = re.compile(r"\s+")
DOI_PREFIX = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:)", re.IGNORECASE)
ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(.+)$")
ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/([^?#\s]+?)(?:v\d+)?(?:\.pdf)?$", re.IGNORECASE)
ARXIV_VERSION = re.compile(r"v\d+$")
OPENALEX_ID = re.compile(r"[WAISTPFC](\d+)$")  # any OpenAlex entity: W works, A authors, ...


def clean_text(s: str | None) -> str:
    """Strip markup and entities, collapse whitespace, NFC."""
    if not s:
        return ""
    s = html.unescape(TAG.sub(" ", s))
    return unicodedata.normalize("NFC", SPACE.sub(" ", s).strip())


def norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    return DOI_PREFIX.sub("", doi.strip()).lower()


def norm_arxiv(arxiv: str | None) -> str:
    if not arxiv:
        return ""
    a = arxiv.strip().lower()
    a = a.removeprefix("arxiv:")
    return ARXIV_VERSION.sub("", a)


def openalex_num(oa_id: str | None) -> int:
    """`https://openalex.org/W2741809807` → 2741809807 (works, authors, sources…); 0 if absent."""
    if not oa_id:
        return 0
    m = OPENALEX_ID.search(oa_id)
    return int(m.group(1)) if m else 0


def abstract_from_inverted_index(inv: dict[str, list[int]] | None) -> str:
    """OpenAlex ships abstracts as {word: [positions]}; rebuild the word sequence."""
    if not inv:
        return ""
    slots: dict[int, str] = {}
    for word, positions in inv.items():
        for p in positions:
            slots[p] = word
    return clean_text(" ".join(slots[i] for i in sorted(slots)))


@dataclass
class Paper:
    """One corpus paper, source-independent. Field meanings follow doc 04 §5 to §6."""

    source: str  # "litsearch" | "openalex"
    openalex_id: int = 0
    s2_corpus_id: int = 0
    title: str = ""
    abstract: str = ""
    year: int = 0
    pub_date: str = ""
    authors: list[str] = field(default_factory=list)
    author_ids: list[int] = field(default_factory=list)
    venue: str = ""
    doi: str = ""
    arxiv_id: str = ""
    mag_id: int = 0
    language: str = ""
    work_type: str = ""
    field_name: str = ""
    subfield_name: str = ""
    cited_by: int = 0
    cites_last_2y: int = 0
    is_oa: bool = False
    oa_url: str = ""
    is_retracted: bool = False
    references_oa: list[int] = field(default_factory=list)
    references_s2: list[int] = field(default_factory=list)
    # S2 corpus ids of duplicates merged into this paper (S2 sometimes lists a preprint and its
    # published version separately; LitSearch gold labels may point at either).
    s2_aliases: list[int] = field(default_factory=list)

    @property
    def is_preprint(self) -> bool:
        return self.work_type == "preprint" or "arxiv" in self.venue.lower()

    @property
    def embed_text(self) -> str:
        """The exact text embedded locally and by Workers AI (spike 05 parity format)."""
        return f"{self.title}. {self.abstract}" if self.abstract else self.title


def _arxiv_from_work(w: dict[str, Any], doi: str) -> str:
    m = ARXIV_DOI.match(doi)
    if m:
        return norm_arxiv(m.group(1))
    loc = w.get("primary_location") or {}
    url = loc.get("landing_page_url") or ""
    m2 = ARXIV_URL.search(url)
    return norm_arxiv(m2.group(1)) if m2 else ""


def from_openalex(w: dict[str, Any], as_of_year: int) -> Paper:
    """Normalise one OpenAlex work (fields of `WORK_FIELDS`)."""
    doi = norm_doi(w.get("doi"))
    loc = w.get("primary_location") or {}
    source = loc.get("source") or {}
    topic = w.get("primary_topic") or {}
    oa = w.get("open_access") or {}
    ids = w.get("ids") or {}
    authorships = w.get("authorships") or []
    recent = sum(
        int(c.get("cited_by_count", 0))
        for c in (w.get("counts_by_year") or [])
        if int(c.get("year", 0)) >= as_of_year - 1
    )
    mag = ids.get("mag")
    return Paper(
        source="openalex",
        openalex_id=openalex_num(w.get("id")),
        title=clean_text(w.get("title")),
        abstract=abstract_from_inverted_index(w.get("abstract_inverted_index")),
        year=int(w.get("publication_year") or 0),
        pub_date=str(w.get("publication_date") or ""),
        authors=[clean_text((a.get("author") or {}).get("display_name")) for a in authorships],
        author_ids=[openalex_num((a.get("author") or {}).get("id")) for a in authorships],
        venue=clean_text(source.get("display_name")),
        doi=doi,
        arxiv_id=_arxiv_from_work(w, doi),
        mag_id=int(mag) if mag and str(mag).isdigit() else 0,
        language=str(w.get("language") or ""),
        work_type=str(w.get("type") or ""),
        field_name=str((topic.get("field") or {}).get("display_name") or ""),
        subfield_name=str((topic.get("subfield") or {}).get("display_name") or ""),
        cited_by=int(w.get("cited_by_count") or 0),
        cites_last_2y=recent,
        is_oa=bool(oa.get("is_oa")),
        oa_url=str(oa.get("oa_url") or ""),
        is_retracted=bool(w.get("is_retracted")),
        references_oa=[openalex_num(r) for r in (w.get("referenced_works") or []) if r],
    )
