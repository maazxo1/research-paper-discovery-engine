"""Graph metrics and the 12-byte feature records (doc 04 §6, doc 06 §4).

- In-corpus citation graph: OpenAlex `referenced_works` and LitSearch's S2 citations, both
  mapped to corpus rows; self-loops and duplicates removed.
  A citation to a paper published more than a year *after* the citing paper is dropped
  (metadata error: a reference cannot be newer than the work, allowing one year for
  preprint/publication gaps).
- PageRank, damping d = 0.5 (Chen, Xie, Maslov & Redner, "Finding scientific gems with
  Google's PageRank algorithm", J. Informetrics 2007: citation chains are short, so a
  surfer follows about two links, not the web's ~6.7 at d = 0.85), dangling mass spread
  uniformly.
- CiteRank (Walker et al., "Ranking scientific publications using a model of network
  traffic", J. Stat. Mech. 2007): walkers start at papers with probability ∝ exp(-age/τ),
  τ = 2.6 years, and follow a citation with probability α = 0.5, so recent influence counts.
- Everything stored as percentiles x 255 or log-quantised counts, one byte each.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from rpde_pipeline.normalize import Paper

log = logging.getLogger(__name__)

I64 = npt.NDArray[np.int64]
F64 = npt.NDArray[np.float64]
U8 = npt.NDArray[np.uint8]

SURVEY = re.compile(r"\b(survey|review|overview|tutorial|primer)\b", re.IGNORECASE)
CITERANK_TAU = 2.6
CITERANK_ALPHA = 0.5
PAGERANK_DAMPING = 0.5
MAX_FORWARD_YEARS = 1
MIN_VENUE_PAPERS = 5


def citation_edges(papers: Sequence[Paper]) -> tuple[I64, I64]:
    """(citing_row, cited_row) for every in-corpus citation: deduplicated, sorted, without
    self-loops or citations of papers more than MAX_FORWARD_YEARS newer than the citer."""
    by_oa = {p.openalex_id: i for i, p in enumerate(papers) if p.openalex_id}
    by_s2 = {p.s2_corpus_id: i for i, p in enumerate(papers) if p.s2_corpus_id}
    src: list[int] = []
    dst: list[int] = []
    for i, p in enumerate(papers):
        for refs, index in ((p.references_oa, by_oa), (p.references_s2, by_s2)):
            for r in refs:
                j = index.get(r)
                if j is not None:
                    src.append(i)
                    dst.append(j)
    n = len(papers)
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    years = np.array([p.year for p in papers], dtype=np.int64)
    keep = s != d
    known = (years[s] > 0) & (years[d] > 0)
    keep &= ~(known & (years[d] > years[s] + MAX_FORWARD_YEARS))
    key = np.unique(s[keep] * n + d[keep])  # sorted, deduplicated
    return key // n, key % n


def _transition(n: int, src: I64, dst: I64) -> sp.csr_matrix:
    """Column-stochastic over out-links: M[j, i] = 1/outdeg(i) for an edge i → j."""
    out_deg = np.bincount(src, minlength=n).astype(np.float64)
    w = 1.0 / out_deg[src]
    return sp.csr_matrix((w, (dst, src)), shape=(n, n))


def pagerank(n: int, src: I64, dst: I64, iters: int = 100, tol: float = 1e-10) -> F64:
    m = _transition(n, src, dst)
    dangling = np.bincount(src, minlength=n) == 0
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        nxt = PAGERANK_DAMPING * (m @ r + r[dangling].sum() / n) + (1 - PAGERANK_DAMPING) / n
        if np.abs(nxt - r).sum() < tol:
            return np.asarray(nxt, dtype=np.float64)
        r = nxt
    return r


def citerank(
    n: int, src: I64, dst: I64, age_years: F64, iters: int = 60, tol: float = 1e-12
) -> F64:
    """T = Σ_k (α W)^k ρ with ρ ∝ exp(-age/τ) (the series converges since α < 1)."""
    m = _transition(n, src, dst)
    rho = np.exp(-np.maximum(age_years, 0) / CITERANK_TAU)
    rho /= rho.sum()
    term = rho.copy()
    total = rho.copy()
    for _ in range(iters):
        term = CITERANK_ALPHA * (m @ term)
        total += term
        if term.sum() < tol:
            break
    return total


def percentile_u8(x: F64) -> U8:
    """Rank percentile in [0, 255]; ties share the average rank."""
    if len(x) == 0:
        return np.zeros(0, np.uint8)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x))
    # average ranks over ties
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    avg = sums[inv] / counts[inv]
    denom = max(1, len(x) - 1)
    return np.round(255 * avg / denom).astype(np.uint8)


def log_count_u8(n: npt.NDArray[np.int64]) -> U8:
    """round(16 · log2(1 + n)) capped at 255 (= index-format `quantizeLogCount`)."""
    q = np.minimum(255, np.floor(16 * np.log2(1 + np.maximum(n, 0)) + 0.5))
    return np.asarray(q, dtype=np.uint8)


def grouped_percentile_u8(x: F64, group: I64) -> U8:
    """`percentile_u8` computed separately inside each group, vectorised (one sort)."""
    n = len(x)
    out = np.zeros(n, dtype=np.uint8)
    if n == 0:
        return out
    order = np.lexsort((x, group))
    g, v = group[order], x[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    sizes = np.diff(np.r_[starts, n])
    pos = np.arange(n) - np.repeat(starts, sizes)  # rank within group
    # Average rank over ties (same group and value).
    run = np.flatnonzero(np.r_[True, (g[1:] != g[:-1]) | (v[1:] != v[:-1])])
    run_len = np.diff(np.r_[run, n])
    run_id = np.repeat(np.arange(len(run)), run_len)
    avg = np.bincount(run_id, weights=pos) / run_len
    denom = np.maximum(1, np.repeat(sizes, sizes) - 1)
    out[order] = np.round(255 * avg[run_id] / denom).astype(np.uint8)
    return out


@dataclass
class FeatureTable:
    """Per-row features (corpus order) plus the dictionaries the manifest records."""

    year: npt.NDArray[np.int64]
    field: npt.NDArray[np.uint8]
    subfield: npt.NDArray[np.uint16]
    flags: U8
    cites_log: U8
    velocity: U8
    citerank_p: U8
    pagerank_p: U8
    cite_pctl_age: U8
    venue_prior: U8
    fields: list[str]
    subfields: list[str]
    in_corpus_edges: int


def _dictionary(values: Sequence[str], limit: int) -> tuple[list[str], dict[str, int]]:
    """Index 0 = unknown; then by frequency, ties alphabetical."""
    counts = Counter(v for v in values if v)
    names = ["", *sorted(counts, key=lambda v: (-counts[v], v))[: limit - 1]]
    return names, {v: i for i, v in enumerate(names)}


def compute(papers: Sequence[Paper], as_of_year: int) -> FeatureTable:
    n = len(papers)
    src, dst = citation_edges(papers)
    log.info("in-corpus citation edges: %d (%.1f per paper)", len(src), len(src) / max(1, n))
    years = np.array([p.year for p in papers], dtype=np.int64)
    age = np.where(years > 0, as_of_year - years, 10).astype(np.float64)
    pr = pagerank(n, src, dst)
    cr = citerank(n, src, dst, age)
    in_corpus = np.bincount(dst, minlength=n)
    cited = np.array([p.cited_by for p in papers], dtype=np.int64)
    cited = np.where(cited > 0, cited, in_corpus)  # LitSearch papers OpenAlex did not match
    recent = np.array([p.cites_last_2y for p in papers], dtype=np.int64)

    fields, f_idx = _dictionary([p.field_name for p in papers], 256)
    subfields, s_idx = _dictionary([p.subfield_name for p in papers], 65536)
    field = np.array([f_idx.get(p.field_name, 0) for p in papers], dtype=np.uint8)
    subfield = np.array([s_idx.get(p.subfield_name, 0) for p in papers], dtype=np.uint16)

    # Citation percentile within (year, field): fair across paper ages and disciplines.
    cite_pctl = grouped_percentile_u8(cited.astype(np.float64), years * 256 + field)

    # Venue prior: percentile of the venue's mean log-citations (venues with ≥ 5 papers).
    logc = np.log1p(cited.astype(np.float64))
    venue_rows: dict[str, list[int]] = {}
    for i, p in enumerate(papers):
        if p.venue:
            venue_rows.setdefault(p.venue.casefold(), []).append(i)
    big = {v: r for v, r in venue_rows.items() if len(r) >= MIN_VENUE_PAPERS}
    venue_prior = np.full(n, 128, dtype=np.uint8)
    if big:
        names = list(big)
        means = np.array([logc[big[v]].mean() for v in names])
        pct = percentile_u8(means)
        for v, q in zip(names, pct, strict=True):
            venue_prior[big[v]] = q

    flags = np.zeros(n, dtype=np.uint8)
    for i, p in enumerate(papers):
        f = 0
        f |= 1 if p.is_oa else 0
        f |= 2 if p.is_retracted else 0
        f |= 4 if p.abstract else 0
        f |= 8 if p.is_preprint else 0
        f |= 16 if SURVEY.search(p.title) else 0
        flags[i] = f

    return FeatureTable(
        year=np.where((years > 1900) & (years <= 2155), years, 0),
        field=field,
        subfield=subfield,
        flags=flags,
        cites_log=log_count_u8(cited),
        velocity=log_count_u8(recent),
        citerank_p=percentile_u8(cr),
        pagerank_p=percentile_u8(pr),
        cite_pctl_age=cite_pctl,
        venue_prior=venue_prior,
        fields=fields,
        subfields=subfields,
        in_corpus_edges=len(src),
    )
