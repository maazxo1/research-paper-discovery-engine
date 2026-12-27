"""Append-only JSON-lines logs that survive a crash (judgements, calibration grades).

A reader skips lines a crash tore (NUL bytes after a power cut, a write cut off mid-line):
those records are simply produced again. A writer first ends a cut-off last line, so its
appends start on a line of their own, and flushes to disk every `SYNC_EVERY` records.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

log = logging.getLogger(__name__)

SYNC_EVERY = 200


def read_log(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("rb") as f:
        for n, raw in enumerate(f, 1):
            line = raw.replace(b"\x00", b"").strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                log.warning("%s line %d is torn; that record is produced again", path.name, n)


def end_with_newline(path: Path) -> None:
    if path.exists() and path.stat().st_size:
        with path.open("rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")


def open_for_append(path: Path) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    end_with_newline(path)
    return path.open("a", encoding="utf-8", newline="\n")


def sync(f: TextIO) -> None:
    f.flush()
    os.fsync(f.fileno())
