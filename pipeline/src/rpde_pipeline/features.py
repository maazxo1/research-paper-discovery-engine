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
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import scipy.sparse as sp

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
# The corpus columns this module reads (corpus.read_columns).
COLUMNS = (
    "openalex_id",
    "s2_corpus_id",
    "references_oa",
    "references_s2",
    "year",
    "cited_by",
    "cites_last_2y",
    "field_name",
    "subfield_name",
    "venue",
    "work_type",
    "is_oa",
    "is_retracted",
    "title",
    "abstract",
)


def _ints(corpus: pa.Table, column: str) -> I64:
    return np.asarray(corpus[column].to_numpy(), dtype=np.int64)


def _list_lengths(corpus: pa.Table, column: str) -> I64:
    lengths = pc.fill_null(pc.list_value_length(corpus[column]), 0)
    return np.asarray(lengths.to_numpy(), dtype=np.int64)


def _resolve(ids: I64, refs: I64) -> I64:
    """The row whose id equals each reference, or -1. Id 0 means "no id"."""
    order = np.argsort(ids, kind="stable")
    ranked = ids[order]
    pos = np.searchsorted(ranked, refs, side="right") - 1
    found = (pos >= 0) & (refs != 0)
    found[found] = ranked[pos[found]] == refs[found]
    rows = np.full(len(refs), -1, dtype=np.int64)
    rows[found] = order[pos[found]]
    return rows


def citation_edges(corpus: pa.Table) -> tuple[I64, I64]:
    """(citing_row, cited_row) for every in-corpus citation: deduplicated, sorted, without
    self-loops or citations of papers more than MAX_FORWARD_YEARS newer than the citer."""
    n = corpus.num_rows
    years = _ints(corpus, "year")
    keys: list[I64] = []
    for refs, ids in (("references_oa", "openalex_id"), ("references_s2", "s2_corpus_id")):
        cited = pc.list_flatten(corpus[refs]).to_numpy().astype(np.int64)
        d = _resolve(_ints(corpus, ids), cited)
        s = np.repeat(np.arange(n), _list_lengths(corpus, refs))
        known = (years[s] > 0) & (years[d] > 0)
        keep = (d >= 0) & (s != d) & ~(known & (years[d] > years[s] + MAX_FORWARD_YEARS))
        keys.append(s[keep] * n + d[keep])
    key = np.unique(np.concatenate(keys))  # sorted, deduplicated
    return key // max(1, n), key % max(1, n)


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
    n_refs: I64  # length of the paper's reference list, in or out of the corpus
    fields: list[str]
    subfields: list[str]
    in_corpus_edges: int


def _codes(corpus: pa.Table, column: str) -> tuple[list[str], I64]:
    """(distinct values, index of each row's value)."""
    encoded = pc.dictionary_encode(pc.fill_null(corpus[column], "")).combine_chunks()
    if isinstance(encoded, pa.ChunkedArray):  # combine_chunks keeps chunks when it must
        encoded = encoded.unify_dictionaries().combine_chunks()
    return encoded.dictionary.to_pylist(), encoded.indices.to_numpy().astype(np.int64)


def _dictionary(corpus: pa.Table, column: str, limit: int) -> tuple[list[str], I64]:
    """(names, name index of each row). Index 0 = unknown; then by frequency, ties
    alphabetical; names beyond `limit` become unknown."""
    values, codes = _codes(corpus, column)
    counts = np.bincount(codes, minlength=len(values))
    ranked = sorted((c for c, v in enumerate(values) if v), key=lambda c: (-counts[c], values[c]))
    ranked = ranked[: limit - 1]
    index = np.zeros(len(values), dtype=np.int64)
    index[ranked] = np.arange(1, len(ranked) + 1)
    return ["", *(values[c] for c in ranked)], index[codes]


def _topics(corpus: pa.Table) -> tuple[list[str], I64, list[str], I64]:
    """Field and subfield names, and each row's index into them.

    The index stores a paper's field only through its subfield (doc 04 §4), so a subfield
    entry is a (field, subfield) pair: the same name under two fields is two entries, and a
    field whose papers have no subfield gets an entry with an empty name. Entry 0 is a paper
    with neither; pairs beyond one byte, the rarest, join it.
    """
    fields, field = _dictionary(corpus, "field_name", 256)
    names, sub = _codes(corpus, "subfield_name")
    pairs, row_pair, counts = np.unique(
        field * len(names) + sub, return_inverse=True, return_counts=True
    )
    labels = [(names[p % len(names)], fields[p // len(names)]) for p in pairs.tolist()]
    ranked = sorted(
        (i for i, label in enumerate(labels) if any(label)),
        key=lambda i: (-counts[i], labels[i]),
    )[: 256 - 1]
    index = np.zeros(len(labels), dtype=np.int64)
    index[ranked] = np.arange(1, len(ranked) + 1)
    subfield = index[row_pair]
    field[subfield == 0] = 0
    return fields, field, ["", *(labels[i][0] for i in ranked)], subfield


def _venue_prior(venues: list[str], codes: I64, cited: I64) -> U8:
    """Percentile of the venue's mean log-citations (venues with >= MIN_VENUE_PAPERS papers;
    128 for the others). Spellings that differ only in case are one venue."""
    out = np.full(len(codes), 128, dtype=np.uint8)
    folded: dict[str, int] = {}
    merged = np.array([folded.setdefault(v.casefold(), len(folded)) for v in venues], np.int64)
    group = merged[codes]
    logc = np.log1p(cited.astype(np.float64))
    by_group = np.argsort(group, kind="stable")
    sizes = np.bincount(group, minlength=len(folded))
    members = np.split(by_group, np.cumsum(sizes)[:-1])
    blank = folded.get("")
    big = [m for g, m in enumerate(members) if g != blank and len(m) >= MIN_VENUE_PAPERS]
    if big:
        pct = percentile_u8(np.array([logc[m].mean() for m in big]))
        for m, q in zip(big, pct, strict=True):
            out[m] = q
    return out


def _flags(corpus: pa.Table, venues: list[str], venue_codes: I64) -> U8:
    preprint_venue = np.array(["arxiv" in v.lower() for v in venues], dtype=bool)[venue_codes]
    preprint_type = pc.fill_null(pc.equal(corpus["work_type"], "preprint"), False).to_numpy()
    survey = [SURVEY.search(t) is not None for t in corpus["title"].to_pylist()]
    bits = (
        corpus["is_oa"].to_numpy(),
        corpus["is_retracted"].to_numpy(),
        pc.greater(pc.binary_length(corpus["abstract"]), 0).to_numpy(),
        preprint_type | preprint_venue,
        np.array(survey, dtype=bool),
    )
    flags = np.zeros(corpus.num_rows, dtype=np.uint8)
    for bit, on in enumerate(bits):
        flags |= np.asarray(on, dtype=bool).astype(np.uint8) << bit
    return flags


def compute(corpus: pa.Table, edges: tuple[I64, I64], as_of_year: int) -> FeatureTable:
    """Features of every corpus row. `corpus` needs COLUMNS; `edges` is `citation_edges`."""
    n = corpus.num_rows
    src, dst = edges
    log.info("in-corpus citation edges: %d (%.1f per paper)", len(src), len(src) / max(1, n))
    years = _ints(corpus, "year")
    age = np.where(years > 0, as_of_year - years, 10).astype(np.float64)
    pr = pagerank(n, src, dst)
    cr = citerank(n, src, dst, age)
    cited = _ints(corpus, "cited_by")
    # LitSearch papers OpenAlex did not match have no count of their own.
    cited = np.where(cited > 0, cited, np.bincount(dst, minlength=n))
    fields, field, subfields, subfield = _topics(corpus)
    venues, venue_codes = _codes(corpus, "venue")

    return FeatureTable(
        year=np.where((years > 1900) & (years <= 2155), years, 0),
        field=field.astype(np.uint8),
        subfield=subfield.astype(np.uint16),
        flags=_flags(corpus, venues, venue_codes),
        cites_log=log_count_u8(cited),
        velocity=log_count_u8(_ints(corpus, "cites_last_2y")),
        citerank_p=percentile_u8(cr),
        pagerank_p=percentile_u8(pr),
        # Citation percentile within (year, field): fair across paper ages and disciplines.
        cite_pctl_age=grouped_percentile_u8(cited.astype(np.float64), years * 256 + field),
        venue_prior=_venue_prior(venues, venue_codes, cited),
        n_refs=np.maximum(
            _list_lengths(corpus, "references_oa"), _list_lengths(corpus, "references_s2")
        ),
        fields=fields,
        subfields=subfields,
        in_corpus_edges=len(src),
    )
