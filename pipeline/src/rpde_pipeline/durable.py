"""Crash-safe file writes for long, resumable jobs.

A resumable job trusts that a file which exists is complete. Writing to a temporary name and
renaming is not enough on its own: after a power cut the file system can keep the rename but
not the data, leaving a zero-filled file under the final name (seen on 2026-12-24: an
OpenAlex cache entry of NUL bytes stopped `rpde full fetch`). The data is therefore flushed
to disk (`fsync`) before the rename, and readers treat an unreadable entry as missing.
"""

from __future__ import annotations

import os
from pathlib import Path


def fsync_file(path: Path) -> None:
    """Flushes a written file's data to disk."""
    with path.open("rb+") as f:
        os.fsync(f.fileno())


def replace_durably(tmp: Path, dest: Path) -> None:
    """Moves a fully written `tmp` onto `dest` only after its data is on disk."""
    fsync_file(tmp)
    os.replace(tmp, dest)


def write_bytes_durably(dest: Path, data: bytes) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)
