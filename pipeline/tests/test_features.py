import numpy as np
import pyarrow as pa
from hypothesis import given, settings
from hypothesis import strategies as st

from rpde_pipeline.corpus import to_table
from rpde_pipeline.features import (
    CITERANK_ALPHA,
    PAGERANK_DAMPING,
    _topics,
    citation_edges,
    citerank,
    compute,
    grouped_percentile_u8,
    pagerank,
    percentile_u8,
)
from rpde_pipeline.normalize import Paper


@settings(max_examples=200)
@given(st.lists(st.tuples(st.integers(0, 4), st.integers(0, 6)), min_size=1, max_size=60))
def test_grouped_percentile_equals_per_group_reference(rows: list[tuple[int, int]]) -> None:
    group = np.array([g for g, _ in rows], dtype=np.int64)
    x = np.array([v for _, v in rows], dtype=np.float64)
    want = np.zeros(len(rows), dtype=np.uint8)
    for g in np.unique(group):
        idx = np.flatnonzero(group == g)
        want[idx] = percentile_u8(x[idx])
    np.testing.assert_array_equal(grouped_percentile_u8(x, group), want)


def test_pagerank_matches_closed_form_on_a_chain() -> None:
    # 0 -> 1: node 1 dangles. With d and uniform dangling mass, solve the 2x2 system.
    n, d = 2, PAGERANK_DAMPING
    r = pagerank(n, np.array([0]), np.array([1]), tol=1e-15, iters=1000)
    # r0 = d*r1/2 + (1-d)/2 ; r1 = d*(r0 + r1/2) + (1-d)/2
    a = np.array([[1, -d / 2], [-d, 1 - d / 2]])
    b = np.full(2, (1 - d) / 2)
    np.testing.assert_allclose(r, np.linalg.solve(a, b), atol=1e-12)
    assert abs(r.sum() - 1) < 1e-12


def test_citerank_is_the_neumann_series() -> None:
    # 0 cites 1, 1 cites 2 (both single out-links): T = rho + a W rho + a^2 W^2 rho.
    age = np.array([0.0, 2.0, 4.0])
    t = citerank(3, np.array([0, 1]), np.array([1, 2]), age, tol=0)
    rho = np.exp(-age / 2.6)
    rho /= rho.sum()
    a = CITERANK_ALPHA
    want = rho + a * np.array([0, rho[0], rho[1]]) + a * a * np.array([0, 0, rho[0]])
    np.testing.assert_allclose(t, want, atol=1e-12)


def test_citation_edges_drop_self_loops_duplicates_and_future_citations() -> None:
    papers = [
        Paper(source="openalex", openalex_id=1, year=2020, references_oa=[2, 2, 1, 3]),
        Paper(source="openalex", openalex_id=2, year=2018),
        Paper(source="openalex", openalex_id=3, year=2023),  # 3 years after the citer
        Paper(source="litsearch", s2_corpus_id=9, year=2021, references_s2=[9]),
    ]
    src, dst = citation_edges(to_table(papers))
    assert list(zip(src.tolist(), dst.tolist(), strict=True)) == [(0, 1)]


def test_compute_dictionaries_flags_and_venue_prior() -> None:
    def paper(i: int, **kw: object) -> Paper:
        return Paper(source="openalex", openalex_id=i + 1, year=2020, title="T", **kw)  # type: ignore[arg-type]

    papers = [
        # One venue in two spellings, 5 papers together: enough for a prior, and the best one.
        *(paper(i, venue="NeurIPS" if i % 2 else "NEURIPS", cited_by=100) for i in range(5)),
        *(paper(i, venue="Workshop", cited_by=1) for i in range(5, 10)),
        paper(10, venue="Rare", cited_by=9_999, field_name="B"),
        paper(11, venue="arXiv (Cornell)", field_name="A", abstract="x", is_oa=True),
        paper(12, work_type="preprint", field_name="A", is_retracted=True),
        Paper(source="openalex", title="A Survey of X", field_name="B", year=1800),
    ]
    corpus = to_table(papers)
    f = compute(corpus, citation_edges(corpus), 2026)
    assert f.venue_prior.tolist() == [255] * 5 + [0] * 5 + [128] * 4
    assert f.fields == ["", "A", "B"]  # unknown first, then by count, ties alphabetical
    assert f.field.tolist() == [0] * 10 + [2, 1, 1, 2]
    assert f.flags.tolist() == [0] * 11 + [1 | 4 | 8, 2 | 8, 16]
    assert f.year[-1] == 0  # outside the storable range


def test_every_subfield_entry_has_one_field() -> None:
    rows = [
        ("CS", "AI"),
        ("CS", "AI"),
        ("Maths", ""),  # an arXiv paper OpenAlex does not know
        ("CS", ""),
        ("", ""),
        ("Medicine", "Pharmacology"),
        ("Pharmacy", "Pharmacology"),
    ]
    table = pa.table({"field_name": [r[0] for r in rows], "subfield_name": [r[1] for r in rows]})
    fields, field, subfields, subfield = _topics(table)
    assert [(fields[f], subfields[s]) for f, s in zip(field, subfield, strict=True)] == rows
    assert len({(int(s), int(f)) for f, s in zip(field, subfield, strict=True)}) == len(subfields)
    assert (int(subfield[4]), int(field[4])) == (0, 0)


def test_more_subfields_than_one_byte_holds() -> None:
    names = [f"S{i:03}" for i in range(300)]
    table = pa.table({"field_name": ["CS"] * 301, "subfield_name": [*names, "S299"]})
    _, field, subfields, subfield = _topics(table)
    assert len(subfields) == 256 and subfield.max() == 255
    assert subfields[subfield[299]] == "S299"  # the most frequent stays
    assert (field[subfield == 0] == 0).all()
