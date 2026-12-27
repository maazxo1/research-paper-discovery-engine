"""OpenAlex API client (step B of ADR-024), CC0 data.

- Authenticated with the free key from pipeline/.env ($1/day = 10,000 requests; no payment
  method exists, so going over the limit is refused, never billed). The key is sent as the
  `api_key` parameter and never logged, cached or written to disk.
- Every response is cached under data/raw/openalex/cache/, keyed by a hash of the request
  without the key, so reruns and resumed runs cost no requests.
- Polite: at most 8 requests/s, exponential backoff on 429/5xx honouring Retry-After, and a
  hard per-run request budget.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import time
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from rpde_pipeline.config import RAW_OPENALEX, openalex_api_key
from rpde_pipeline.durable import write_bytes_durably

log = logging.getLogger(__name__)

API = "https://api.openalex.org"
USER_AGENT = "rpde-pipeline/0.1 (research paper discovery engine; course project)"
PER_PAGE = 200
MAX_IDS_PER_FILTER = 100  # OpenAlex OR-filter limit
MIN_INTERVAL_S = 1 / 8

# Fields we use (doc 05 §3). `select` cuts response size several-fold.
WORK_FIELDS = (
    "id,doi,title,publication_year,publication_date,ids,language,type,primary_location,"
    "authorships,cited_by_count,counts_by_year,referenced_works,abstract_inverted_index,"
    "primary_topic,open_access,is_retracted"
)

Json = dict[str, Any]


class BudgetExceededError(RuntimeError):
    """The run would exceed its request budget; cached responses are kept."""


@dataclass
class OpenAlexClient:
    cache_dir: Path = RAW_OPENALEX / "cache"
    max_requests: int = 2_000
    api_key: str | None = None
    timeout_s: float = 60.0
    requests_made: int = 0
    cache_hits: int = 0
    _last: float = 0.0
    _http: httpx.Client | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.api_key is None:
            self.api_key = openalex_api_key()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(
                base_url=API, timeout=self.timeout_s, headers={"User-Agent": USER_AGENT}
            )
        return self._http

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    @staticmethod
    def cache_key(path: str, params: dict[str, str]) -> str:
        public = {k: v for k, v in sorted(params.items()) if k != "api_key"}
        raw = json.dumps([path, public], separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def get(self, path: str, params: dict[str, str]) -> Json:
        """GET with cache, rate limiting, retries and the request budget."""
        cached = self.cache_dir / f"{self.cache_key(path, params)}.json.gz"
        if cached.exists():
            try:
                data: Json = json.loads(gzip.decompress(cached.read_bytes()))
            except (OSError, EOFError, zlib.error, ValueError):
                # Torn by a crash (e.g. NUL bytes after a power cut): fetch it again.
                log.warning("unreadable cache entry %s; fetching it again", cached.name)
                cached.unlink(missing_ok=True)
            else:
                self.cache_hits += 1
                return data
        if self.requests_made >= self.max_requests:
            raise BudgetExceededError(f"request budget of {self.max_requests} reached")
        query = dict(params)
        if self.api_key:
            query["api_key"] = self.api_key
        delay = 2.0
        for attempt in range(8):
            wait = self._last + MIN_INTERVAL_S - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests_made += 1
            try:
                resp = self._client().get(path, params=query)
            except httpx.TransportError:
                if attempt == 7:
                    raise
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code == 200:
                body: Json = resp.json()
                write_bytes_durably(cached, gzip.compress(resp.content))
                return body
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 7:
                retry_after = resp.headers.get("Retry-After", "")
                time.sleep(float(retry_after) if retry_after.isdigit() else delay)
                delay *= 2
                continue
            # Never include the URL: it carries the key.
            raise RuntimeError(f"OpenAlex {path} failed: HTTP {resp.status_code}")
        raise RuntimeError("unreachable")

    def iter_filter(
        self, filter_: str, sort: str | None = None, limit: int | None = None
    ) -> Iterator[Json]:
        """Works matching `filter_`, via cursor paging (200 per request)."""
        cursor = "*"
        seen = 0
        while cursor:
            params = {"filter": filter_, "per_page": str(PER_PAGE), "cursor": cursor}
            params["select"] = WORK_FIELDS
            if sort:
                params["sort"] = sort
            page = self.get("/works", params)
            for work in page.get("results", []):
                yield work
                seen += 1
                if limit is not None and seen >= limit:
                    return
            next_cursor = page.get("meta", {}).get("next_cursor") or ""
            if next_cursor == cursor:
                # A repeated cursor would loop forever on our own cache.
                raise RuntimeError("OpenAlex returned the same cursor twice")
            cursor = next_cursor
            if not page.get("results"):
                return

    def sample(self, filter_: str, n: int, seed: int) -> Iterator[Json]:
        """A seeded random sample (OpenAlex `sample`, at most 10,000 per seed)."""
        if not 0 < n <= 10_000:
            raise ValueError("OpenAlex samples are 1..10,000 works")
        pages = (n + PER_PAGE - 1) // PER_PAGE
        for page_no in range(1, pages + 1):
            params = {
                "filter": filter_,
                "sample": str(n),
                "seed": str(seed),
                "per_page": str(PER_PAGE),
                "page": str(page_no),
                "select": WORK_FIELDS,
            }
            yield from self.get("/works", params).get("results", [])

    def by_ids(self, key: str, ids: Iterable[str]) -> Iterator[Json]:
        """Works by external id (`key` = 'ids.mag', 'doi', ...), 100 ids per request."""
        batch: list[str] = []
        for value in ids:
            batch.append(value)
            if len(batch) == MAX_IDS_PER_FILTER:
                yield from self._by_batch(key, batch)
                batch = []
        if batch:
            yield from self._by_batch(key, batch)

    def _by_batch(self, key: str, batch: list[str]) -> Iterator[Json]:
        params = {
            "filter": f"{key}:{'|'.join(batch)}",
            "per_page": str(PER_PAGE),
            "select": WORK_FIELDS,
        }
        yield from self.get("/works", params).get("results", [])
