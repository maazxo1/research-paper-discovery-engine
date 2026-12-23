import json
from pathlib import Path

import httpx
import pytest

from rpde_pipeline.sources.openalex import BudgetExceededError, OpenAlexClient

SECRET = "test-secret-key"


def make_client(tmp_path: Path, handler: object, **kw: int) -> OpenAlexClient:
    c = OpenAlexClient(cache_dir=tmp_path, api_key=SECRET, **kw)  # type: ignore[arg-type]
    c._http = httpx.Client(
        base_url="https://api.openalex.org", transport=httpx.MockTransport(handler)
    )  # type: ignore[arg-type]
    return c


def page(results: list[dict[str, str]], cursor: str | None) -> httpx.Response:
    return httpx.Response(200, json={"meta": {"next_cursor": cursor}, "results": results})


def test_cursor_paging_caching_and_key_never_on_disk(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        assert req.url.params["api_key"] == SECRET
        if req.url.params["cursor"] == "*":
            return page([{"id": "W1"}, {"id": "W2"}], "c2")
        return page([{"id": "W3"}], None)

    c = make_client(tmp_path, handler)
    assert [w["id"] for w in c.iter_filter("x:1")] == ["W1", "W2", "W3"]
    assert len(calls) == 2
    # second run: everything from cache
    c2 = make_client(tmp_path, handler)
    assert [w["id"] for w in c2.iter_filter("x:1")] == ["W1", "W2", "W3"]
    assert len(calls) == 2 and c2.cache_hits == 2
    for f in tmp_path.iterdir():
        assert SECRET not in f.name
    assert OpenAlexClient.cache_key(
        "/works", {"a": "1", "api_key": "k1"}
    ) == OpenAlexClient.cache_key("/works", {"a": "1", "api_key": "k2"})


def test_retries_on_429_then_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _s: None)
    responses = iter(
        [httpx.Response(429, headers={"Retry-After": "1"}), page([{"id": "W1"}], None)]
    )
    c = make_client(tmp_path, lambda _req: next(responses))
    assert [w["id"] for w in c.iter_filter("x:1")] == ["W1"]
    assert c.requests_made == 2


def test_errors_never_leak_the_key(tmp_path: Path) -> None:
    c = make_client(tmp_path, lambda _req: httpx.Response(403, text="forbidden"))
    with pytest.raises(RuntimeError) as err:
        list(c.iter_filter("x:1"))
    assert SECRET not in str(err.value)


def test_request_budget_is_enforced(tmp_path: Path) -> None:
    counter = iter(range(1_000))
    c = make_client(tmp_path, lambda _req: page([{"id": "W"}], f"c{next(counter)}"), max_requests=3)
    with pytest.raises(BudgetExceededError):
        list(c.iter_filter("x:1"))
    assert c.requests_made == 3


def test_repeated_cursor_stops_instead_of_looping(tmp_path: Path) -> None:
    c = make_client(tmp_path, lambda _req: page([{"id": "W"}], "same"))
    with pytest.raises(RuntimeError, match="same cursor"):
        list(c.iter_filter("x:1"))


def test_batches_ids_100_per_request(tmp_path: Path) -> None:
    seen: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        values = req.url.params["filter"].split(":", 1)[1].split("|")
        seen.append(len(values))
        return httpx.Response(200, content=json.dumps({"results": [{"id": v} for v in values]}))

    c = make_client(tmp_path, handler)
    assert len(list(c.by_ids("mag", (str(i) for i in range(250))))) == 250
    assert seen == [100, 100, 50]
