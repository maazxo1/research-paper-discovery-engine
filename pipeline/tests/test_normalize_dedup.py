from hypothesis import given
from hypothesis import strategies as st

from rpde_pipeline.dedup import deduplicate, merge_into, title_key
from rpde_pipeline.normalize import (
    Paper,
    abstract_from_inverted_index,
    clean_text,
    from_openalex,
    norm_arxiv,
    norm_doi,
    openalex_num,
)


def test_clean_text_strips_markup_and_entities() -> None:
    assert clean_text("<jats:p>Deep  &amp; wide\n<i>nets</i></jats:p>") == "Deep & wide nets"
    assert clean_text(None) == ""


def test_id_normalisation_matches_index_format_idkey() -> None:
    assert norm_doi("https://doi.org/10.1145/ABC") == "10.1145/abc"
    assert norm_doi("doi:10.1/X") == "10.1/x"
    assert norm_arxiv("arXiv:2401.01234v3") == "2401.01234"
    assert openalex_num("https://openalex.org/W2741809807") == 2741809807
    assert openalex_num(None) == 0


@given(st.lists(st.text(alphabet="abcdefgh", min_size=1, max_size=6), min_size=1, max_size=40))
def test_abstract_reconstruction_inverts_the_inverted_index(words: list[str]) -> None:
    inv: dict[str, list[int]] = {}
    for i, w in enumerate(words):
        inv.setdefault(w, []).append(i)
    assert abstract_from_inverted_index(inv) == " ".join(words)


def test_from_openalex_maps_fields() -> None:
    w = {
        "id": "https://openalex.org/W42",
        "doi": "https://doi.org/10.48550/arXiv.1706.03762",
        "title": "Attention Is All You Need",
        "publication_year": 2017,
        "publication_date": "2017-06-12",
        "ids": {"mag": "2626778328"},
        "language": "en",
        "type": "preprint",
        "primary_location": {"source": {"display_name": "arXiv (Cornell University)"}},
        "authorships": [
            {"author": {"id": "https://openalex.org/A5", "display_name": "A. Vaswani"}}
        ],
        "cited_by_count": 100,
        "counts_by_year": [
            {"year": 2026, "cited_by_count": 7},
            {"year": 2020, "cited_by_count": 50},
        ],
        "referenced_works": ["https://openalex.org/W1", "https://openalex.org/W2"],
        "abstract_inverted_index": {"The": [0], "dominant": [1]},
        "primary_topic": {"field": {"display_name": "Computer Science"}},
        "open_access": {"is_oa": True, "oa_url": "https://arxiv.org/pdf/1706.03762"},
        "is_retracted": False,
    }
    p = from_openalex(w, as_of_year=2026)
    assert (p.openalex_id, p.mag_id, p.year) == (42, 2626778328, 2017)
    assert p.arxiv_id == "1706.03762"
    assert p.abstract == "The dominant"
    assert p.cites_last_2y == 7
    assert p.references_oa == [1, 2]
    assert p.author_ids == [5]
    assert p.is_preprint
    assert p.embed_text == "Attention Is All You Need. The dominant"


def test_title_key_ignores_case_accents_and_punctuation() -> None:
    assert title_key("Naïve Bayes: A Survey!") == title_key("naive bayes a survey")


def test_dedup_by_ids_and_titles_keeps_the_first_and_merges() -> None:
    lit = Paper(
        source="litsearch", s2_corpus_id=1, title="Dense Passage Retrieval for QA", doi="10.1/x"
    )
    oa_same_doi = Paper(source="openalex", openalex_id=9, title="DPR", doi="10.1/x", cited_by=50)
    oa_same_title = Paper(
        source="openalex", openalex_id=10, title="dense passage retrieval for qa", year=2021
    )
    other = Paper(
        source="openalex", openalex_id=11, title="Something else entirely here", year=2020
    )
    lit.year = 2020
    out, removed = deduplicate([lit, oa_same_doi, oa_same_title, other])
    assert removed == 2
    assert [p.source for p in out] == ["litsearch", "openalex"]
    assert out[0].title == "Dense Passage Retrieval for QA"  # first record's text wins
    assert out[0].openalex_id == 9 and out[0].cited_by == 50  # gaps filled from duplicates


def test_dedup_does_not_merge_short_titles_or_distant_years() -> None:
    a = Paper(source="openalex", openalex_id=1, title="Introduction", year=2020)
    b = Paper(source="openalex", openalex_id=2, title="Introduction", year=2020)
    c = Paper(source="openalex", openalex_id=3, title="A long enough title for matching", year=2010)
    d = Paper(source="openalex", openalex_id=4, title="A long enough title for matching", year=2020)
    out, removed = deduplicate([a, b, c, d])
    assert removed == 0 and len(out) == 4


def test_dedup_keeps_merged_s2_ids_as_aliases() -> None:
    a = Paper(
        source="litsearch",
        s2_corpus_id=1,
        title="A study of things and other things",
        year=2023,
        arxiv_id="2301.00001",
    )
    b = Paper(
        source="litsearch", s2_corpus_id=2, title="A Study of Things and Other Things", year=2024
    )
    c = Paper(source="openalex", openalex_id=9, arxiv_id="2301.00001", title="x")
    d = Paper(
        source="litsearch", s2_corpus_id=3, title="Unrelated paper about something else", year=2020
    )
    out, removed = deduplicate([a, b, c, d])
    assert removed == 2
    assert out[0].s2_corpus_id == 1 and out[0].s2_aliases == [2]
    assert out[0].openalex_id == 9
    assert out[1].s2_aliases == []


def test_field_and_subfield_are_merged_as_a_pair() -> None:
    def merged(keep: tuple[str, str], dup: tuple[str, str]) -> tuple[str, str]:
        a, b = (
            Paper(source="t", openalex_id=1, title="T", field_name=f, subfield_name=s)
            for f, s in (keep, dup)
        )
        merge_into(a, b)
        return a.field_name, a.subfield_name

    ai = ("Computer Science", "Artificial Intelligence")
    assert merged(("Mathematics", ""), ai) == ai
    assert merged(("", ""), ai) == ai
    assert merged(ai, ("Mathematics", "Algebra")) == ai
    assert merged(("Mathematics", ""), ("Physics", "")) == ("Mathematics", "")
    assert merged(("", ""), ("Physics", "")) == ("Physics", "")
