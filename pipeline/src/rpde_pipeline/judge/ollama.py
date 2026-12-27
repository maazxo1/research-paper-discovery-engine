"""A small client for a local Ollama server (http://127.0.0.1:11434, no account, no cost).

Judging is deterministic as far as Ollama allows: temperature 0 and a fixed seed, the
answer constrained to a JSON schema, and Qwen3's thinking mode off (UMBRELA asks for the
scores without reasoning). Failed answers are retried; a judgement that still fails is
reported, never guessed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx

from rpde_pipeline.judge.umbrela import SCHEMA, Judgement, JudgementError, parse

log = logging.getLogger(__name__)
T = TypeVar("T")

DEFAULT_URL = "http://127.0.0.1:11434"
#: The two judge families (plan step 3.6): different makers, so their errors differ.
JUDGES = ("qwen3:8b", "llama3.1:8b")


@dataclass
class Ollama:
    model: str
    url: str = DEFAULT_URL
    retries: int = 3
    timeout_s: float = 120.0
    num_ctx: int = 4096
    _http: httpx.Client | None = field(default=None, repr=False)
    #: Tests replace the transport: (payload) -> response JSON.
    post: Callable[[dict[str, Any]], dict[str, Any]] | None = field(default=None, repr=False)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.post is not None:
            return self.post(payload)
        if self._http is None:
            self._http = httpx.Client(base_url=self.url, timeout=self.timeout_s)
        r = self._http.post("/api/chat", json=payload)
        r.raise_for_status()
        out: dict[str, Any] = r.json()
        return out

    def payload(
        self,
        text: str,
        attempt: int,
        schema: dict[str, Any] = SCHEMA,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        p: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": text}],
            "format": schema,
            "stream": False,
            # A different seed per retry: the same seed would repeat the same bad answer.
            "options": {"temperature": temperature, "seed": attempt, "num_ctx": self.num_ctx},
        }
        if self.model.startswith("qwen3"):
            p["think"] = False
        return p

    def judge(self, text: str) -> Judgement:
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                res = self._post(self.payload(text, attempt))
                return parse(str(res.get("message", {}).get("content", "")))
            except (JudgementError, httpx.HTTPError) as e:
                last = e
                log.warning("%s: attempt %d failed: %s", self.model, attempt + 1, e)
        raise RuntimeError(f"{self.model}: no valid judgement after {self.retries} tries") from last

    def complete(
        self,
        text: str,
        schema: dict[str, Any],
        accept: Callable[[str], T | None],
        temperature: float = 0.0,
    ) -> T | None:
        """The first answer `accept` turns into a value, or None after every retry failed.

        `accept` gets the raw JSON text and returns None to ask for another try (a new seed).
        """
        for attempt in range(self.retries):
            try:
                res = self._post(self.payload(text, attempt, schema, temperature))
            except httpx.HTTPError as e:
                log.warning("%s: attempt %d failed: %s", self.model, attempt + 1, e)
                continue
            value = accept(str(res.get("message", {}).get("content", "")))
            if value is not None:
                return value
        return None

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None
