"""Paths and secrets for the offline pipeline. Nothing here is ever printed or logged."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"  # raw downloads and caches (gitignored)
OUT = REPO / "out"  # pipeline products handed to the TypeScript index builder (gitignored)
RAW_LITSEARCH = DATA / "raw" / "litsearch"
RAW_OPENALEX = DATA / "raw" / "openalex"
#: Expert-graded collections used to check the LLM judges (CSFCube, TREC-COVID).
RAW_CALIBRATION = DATA / "raw" / "calibration"
RAW_SCIFACT = DATA / "raw" / "scifact" / "data"
SAMPLE = OUT / "sample"
FULL = OUT / "full"
PROFILES = {"sample": SAMPLE, "full": FULL}
# Citation counts are as of this year (cites_last_2y, ages, CiteRank).
AS_OF_YEAR = 2026
ENV_FILE = REPO / "pipeline" / ".env"


def profile_dir(name: str) -> Path:
    """Output directory of a corpus profile (`sample` or `full`)."""
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(
            f"unknown corpus profile {name!r}; expected one of {sorted(PROFILES)}"
        ) from None


def openalex_api_key() -> str | None:
    """The OpenAlex key from the environment or pipeline/.env (gitignored). Never log it."""
    key = os.environ.get("OPENALEX_API_KEY")
    if key:
        return key.strip()
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "OPENALEX_API_KEY" and value.strip():
                return value.strip().strip('"').strip("'")
    return None
