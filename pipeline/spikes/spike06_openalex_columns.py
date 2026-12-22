"""Spike 06 (part 1): bytes per column in the OpenAlex works Parquet snapshot.

Reads only Parquet footers (parquet_metadata) for a spread sample of files, so it downloads
almost nothing, then extrapolates each top-level column's share to the full snapshot.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import duckdb

MANIFEST = Path(__file__).parents[2] / "data/spike/openalex-works-manifest.json"
HTTP = "https://openalex.s3.amazonaws.com/"


def main(sample: int = 24) -> None:
    manifest = json.loads(MANIFEST.read_text())
    files = manifest["files"]
    total_bytes = sum(f["meta"]["content_length"] for f in files)
    # Spread the sample by cumulative bytes so large recent partitions are represented.
    step = max(1, len(files) // sample)
    picked = [f["url"].replace("s3://openalex/", HTTP) for f in files[::step]][:sample]

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    per_col: dict[str, int] = defaultdict(int)
    sampled_bytes = 0
    rows = con.execute(
        "SELECT path_in_schema, sum(total_compressed_size) FROM parquet_metadata(?) GROUP BY 1",
        [picked],
    ).fetchall()
    for path, size in rows:
        per_col[str(path).split(",")[0].strip()] += int(size)
        sampled_bytes += int(size)

    print(f"sampled {len(picked)} files; snapshot {total_bytes / 1e9:.1f} GB")
    print(f"{'column':40} {'share':>7} {'est. GB':>9}")
    for col, size in sorted(per_col.items(), key=lambda kv: -kv[1]):
        share = size / sampled_bytes
        print(f"{col:40} {share:7.2%} {share * total_bytes / 1e9:9.1f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
