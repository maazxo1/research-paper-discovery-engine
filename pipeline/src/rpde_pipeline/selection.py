"""Select and fetch the ~1M-paper full corpus (plan step 3.1, doc 05 §2.1, ADR-024 amended).

The corpus is a **stratified sample with proportional allocation**: OpenAlex computer-science
works are split into strata by (publication year, subfield); each era gets a fixed share of
the target, divided over its strata in proportion to their size (largest-remainder rounding);
and each stratum keeps its most cited works. This stops old, highly cited papers from crowding
out recent ones, and big subfields from crowding out small ones.

The cut is computed from OpenAlex `group_by` counts (one request per year), and each stratum is
fetched by cursor paging sorted by citations, stopping at its quota. Only selected works are
ever downloaded (~1M / 200 per page ≈ 5k requests). A stratum's papers are written to their
own Parquet part when it completes, so the fetch resumes stratum by stratum, and the client's
response cache makes re-reading a half-done stratum free.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rpde_pipeline.config import AS_OF_YEAR
from rpde_pipeline.durable import replace_durably
from rpde_pipeline.normalize import Paper, from_openalex
from rpde_pipeline.sources.openalex import BudgetExceededError, OpenAlexClient

log = logging.getLogger(__name__)

# Works we index: English computer-science papers with an abstract, of a scholarly type.
# OpenAlex calls conference papers `conference-paper` (the Crossref label
# `proceedings-article` is rejected by the API).
BASE_FILTER = (
    "primary_topic.field.id:17,has_abstract:true,language:en,type:article|preprint|conference-paper"
)


@dataclass(frozen=True)
class Era:
    """A range of years, the citation floor for its pool, and its share of the corpus."""

    name: str
    first_year: int
    last_year: int
    min_cites: int  # works need cited_by_count >= min_cites to be candidates
    share: float


# Shares of the new papers (the Phase 1-2 sample is added on top and always kept).
# Older papers need more citations to qualify: they have had time to collect them.
ERAS: tuple[Era, ...] = (
    Era("classic", 2000, 2014, 100, 0.08),
    Era("established", 2015, 2023, 5, 0.62),
    Era("recent", 2024, 2026, 1, 0.30),
)
DEFAULT_TARGET = 1_000_000


@dataclass(frozen=True)
class Stratum:
    year: int
    subfield: str  # OpenAlex subfield id, e.g. "https://openalex.org/subfields/1702"
    pool: int  # candidate works in the stratum

    @property
    def key(self) -> str:
        return f"{self.year}-{self.subfield.rsplit('/', 1)[-1]}"


def era_filter(era: Era, year: int) -> str:
    return f"{BASE_FILTER},publication_year:{year},cited_by_count:>{era.min_cites - 1}"


def allocate(pools: Sequence[int], total: int) -> list[int]:
    """Proportional allocation with largest-remainder rounding.

    Returns quotas that sum to min(total, sum(pools)), never exceed a pool, and are
    proportional to pool size up to rounding. Spare quota from capped strata is
    re-distributed over the others.
    """
    if total < 0 or any(p < 0 for p in pools):
        raise ValueError("pools and total must be non-negative")
    quotas = [0] * len(pools)
    remaining = min(total, sum(pools))
    open_ = [i for i, p in enumerate(pools) if p > 0]
    while remaining > 0 and open_:
        weight = sum(pools[i] - quotas[i] for i in open_)
        exact = {i: remaining * (pools[i] - quotas[i]) / weight for i in open_}
        floors = {i: min(math.floor(exact[i]), pools[i] - quotas[i]) for i in open_}
        given = sum(floors.values())
        for i in open_:
            quotas[i] += floors[i]
        left = remaining - given
        # Largest remainders first; ties broken by index for determinism.
        order = sorted(open_, key=lambda i: (-(exact[i] - math.floor(exact[i])), i))
        for i in order:
            if left == 0:
                break
            if quotas[i] < pools[i]:
                quotas[i] += 1
                left -= 1
        remaining = left
        open_ = [i for i in open_ if quotas[i] < pools[i]]
    return quotas


def fetch_strata(client: OpenAlexClient) -> list[tuple[Era, Stratum]]:
    """Candidate counts per (year, subfield): one `group_by` request per year."""
    strata: list[tuple[Era, Stratum]] = []
    for era in ERAS:
        for year in range(era.first_year, era.last_year + 1):
            params = {
                "filter": era_filter(era, year),
                "group_by": "primary_topic.subfield.id",
                "per_page": "200",
            }
            for g in client.get("/works", params).get("group_by", []):
                key, count = str(g.get("key") or ""), int(g.get("count") or 0)
                if key and count > 0:
                    strata.append((era, Stratum(year, key, count)))
    return strata


def plan_quotas(
    strata: Sequence[tuple[Era, Stratum]], target: int = DEFAULT_TARGET
) -> list[tuple[Era, Stratum, int]]:
    """Each era's share of `target`, spread over its strata in proportion to their pools."""
    out: list[tuple[Era, Stratum, int]] = []
    for era in ERAS:
        members = [s for e, s in strata if e == era]
        quotas = allocate([s.pool for s in members], round(target * era.share))
        out.extend((era, s, q) for s, q in zip(members, quotas, strict=True) if q > 0)
    return out


def write_plan(plan: Iterable[tuple[Era, Stratum, int]], path: Path) -> None:
    rows = [
        {"era": e.name, "year": s.year, "subfield": s.subfield, "pool": s.pool, "quota": q}
        for e, s, q in plan
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def read_plan(path: Path) -> list[tuple[Era, Stratum, int]]:
    eras = {e.name: e for e in ERAS}
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        (
            eras[r["era"]],
            Stratum(int(r["year"]), str(r["subfield"]), int(r["pool"])),
            int(r["quota"]),
        )
        for r in rows
    ]


def fetch_stratum(client: OpenAlexClient, era: Era, s: Stratum, quota: int) -> list[Paper]:
    """The `quota` most cited candidates of one stratum."""
    flt = f"{era_filter(era, s.year)},primary_topic.subfield.id:{s.subfield.rsplit('/', 1)[-1]}"
    papers = [
        from_openalex(w, AS_OF_YEAR)
        for w in client.iter_filter(flt, sort="cited_by_count:desc", limit=quota)
    ]
    return papers


@dataclass(frozen=True)
class FetchResult:
    done: int
    pending: int
    papers: int
    budget_exhausted: bool


def fetch_selected(
    client: OpenAlexClient,
    plan: Sequence[tuple[Era, Stratum, int]],
    parts_dir: Path,
    write_part: Callable[[list[Paper], Path], object],
    valid: Callable[[Path], bool] = lambda _p: True,
) -> FetchResult:
    """Fetch every stratum not yet written. Stops cleanly when the request budget runs out.

    `write_part(papers, path)` persists one stratum (injected so tests need no Parquet);
    a part that exists but fails `valid` (torn by a crash) is fetched again.
    """
    parts_dir.mkdir(parents=True, exist_ok=True)
    done = papers = 0
    for era, s, quota in plan:
        path = parts_dir / f"{s.key}.parquet"
        if path.exists():
            if valid(path):
                done += 1
                continue
            log.warning("part %s is unreadable; fetching it again", path.name)
            path.unlink()
        try:
            got = fetch_stratum(client, era, s, quota)
        except BudgetExceededError:
            log.warning("request budget reached; rerun to resume (cached pages cost nothing)")
            return FetchResult(done, len(plan) - done, papers, True)
        tmp = path.with_suffix(".tmp")
        write_part(got, tmp)
        replace_durably(tmp, path)
        done += 1
        papers += len(got)
        if done % 25 == 0:
            log.info("strata %d/%d, %d requests this run", done, len(plan), client.requests_made)
    return FetchResult(done, 0, papers, False)
