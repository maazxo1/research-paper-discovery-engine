from pathlib import Path

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st

from rpde_pipeline.config import profile_dir
from rpde_pipeline.normalize import Paper
from rpde_pipeline.selection import (
    ERAS,
    Era,
    Stratum,
    allocate,
    fetch_selected,
    fetch_strata,
    plan_quotas,
    read_plan,
    write_plan,
)
from rpde_pipeline.sources.openalex import OpenAlexClient

pools_st = st.lists(st.integers(min_value=0, max_value=10_000), min_size=1, max_size=40)


@given(pools_st, st.integers(min_value=0, max_value=200_000))
def test_allocate_sums_caps_and_is_monotone_in_pool(pools: list[int], total: int) -> None:
    q = allocate(pools, total)
    assert sum(q) == min(total, sum(pools))
    assert all(0 <= qi <= pi for qi, pi in zip(q, pools, strict=True))
    # Proportional: a bigger pool never gets fewer than a smaller one (up to 1 for rounding).
    for i, pi in enumerate(pools):
        for j, pj in enumerate(pools):
            if pi > pj:
                assert q[i] >= q[j] - 1


@given(pools_st, st.integers(min_value=0, max_value=200_000))
def test_allocate_is_deterministic(pools: list[int], total: int) -> None:
    assert allocate(pools, total) == allocate(list(pools), total)


def test_allocate_redistributes_capped_strata() -> None:
    # 10 wanted from [1, 100]: proportional gives ~0.1 and ~9.9; the small pool caps at 1.
    assert allocate([1, 100], 10) == [0, 10]
    assert allocate([2, 2, 100], 104) == [2, 2, 100]
    assert allocate([3, 3, 3], 7) == [3, 2, 2]


def test_allocate_rejects_negative() -> None:
    with pytest.raises(ValueError):
        allocate([-1], 1)


def test_plan_gives_each_era_its_share() -> None:
    strata = []
    for era in ERAS:
        for year in range(era.first_year, era.last_year + 1):
            for sub in ("1702", "1705"):
                strata.append((era, Stratum(year, f"https://openalex.org/subfields/{sub}", 50_000)))
    plan = plan_quotas(strata, target=100_000)
    by_era: dict[str, int] = {}
    for era, _s, q in plan:
        by_era[era.name] = by_era.get(era.name, 0) + q
    assert by_era == {e.name: round(100_000 * e.share) for e in ERAS}


def test_plan_round_trips_through_json(tmp_path: Path) -> None:
    era = ERAS[1]
    plan = [(era, Stratum(2020, "https://openalex.org/subfields/1702", 9), 4)]
    write_plan(plan, tmp_path / "plan.json")
    assert read_plan(tmp_path / "plan.json") == plan


def test_profiles() -> None:
    assert profile_dir("sample").name == "sample"
    assert profile_dir("full").name == "full"
    with pytest.raises(ValueError):
        profile_dir("huge")


def _client(tmp_path: Path, handler: object, **kw: int) -> OpenAlexClient:
    c = OpenAlexClient(cache_dir=tmp_path / "cache", api_key="k", **kw)  # type: ignore[arg-type]
    c._http = httpx.Client(
        base_url="https://api.openalex.org", transport=httpx.MockTransport(handler)
    )  # type: ignore[arg-type]
    return c


def _work(i: int) -> dict[str, object]:
    return {"id": f"https://openalex.org/W{i}", "title": f"Paper {i}", "publication_year": 2020}


def test_fetch_strata_uses_group_by(tmp_path: Path) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.params["group_by"] == "primary_topic.subfield.id"
        assert "type:article|preprint|conference-paper" in req.url.params["filter"]
        return httpx.Response(
            200, json={"group_by": [{"key": "https://openalex.org/subfields/1702", "count": 7}]}
        )

    strata = fetch_strata(_client(tmp_path, handler))
    years = sum(e.last_year - e.first_year + 1 for e in ERAS)
    assert len(strata) == years and all(s.pool == 7 for _e, s in strata)


def test_fetch_resumes_and_stops_cleanly_on_budget(tmp_path: Path) -> None:
    era = Era("t", 2020, 2020, 1, 1.0)
    plan = [
        (era, Stratum(2020, "https://openalex.org/subfields/1", 3), 3),
        (era, Stratum(2020, "https://openalex.org/subfields/2", 3), 3),
    ]
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.params["filter"])
        assert req.url.params["sort"] == "cited_by_count:desc"
        base = 100 if req.url.params["filter"].endswith(":1") else 200
        return httpx.Response(
            200,
            json={"meta": {"next_cursor": None}, "results": [_work(base + i) for i in range(5)]},
        )

    written: dict[str, list[Paper]] = {}

    def write_part(papers: list[Paper], path: Path) -> None:
        written[path.stem] = papers
        path.write_bytes(b"x")

    parts = tmp_path / "parts"
    # A budget of one request: the first stratum completes, the second stops the run.
    r1 = fetch_selected(_client(tmp_path, handler, max_requests=1), plan, parts, write_part)
    assert (r1.done, r1.pending, r1.budget_exhausted) == (1, 1, True)
    assert len(written["2020-1"]) == 3  # quota respected, most cited first
    # Resume: the finished stratum is skipped, the other is fetched.
    r2 = fetch_selected(_client(tmp_path, handler, max_requests=5), plan, parts, write_part)
    assert (r2.done, r2.pending, r2.budget_exhausted) == (2, 0, False)
    assert len(calls) == 2
    assert not list(parts.glob("*.tmp"))


def test_quality_gates_pass_and_fail() -> None:
    from rpde_pipeline.corpus import QualityGateError, quality_gates

    good = [
        Paper(source="openalex", title="A", abstract="x", doi="10.1/a", s2_corpus_id=7),
        Paper(source="openalex", title="B", abstract="y", doi="10.1/b", s2_aliases=[8]),
    ]
    assert quality_gates(good, [7, 8])["duplicate_ids"] == 0
    with pytest.raises(QualityGateError, match="required"):
        quality_gates(good, [9])
    with pytest.raises(QualityGateError, match="duplicate"):
        quality_gates([*good, Paper(source="openalex", title="C", abstract="z", doi="10.1/a")])
    with pytest.raises(QualityGateError, match="abstract"):
        quality_gates([Paper(source="openalex", title="D")])
