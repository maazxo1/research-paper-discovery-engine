"""Spike 06 (part 2): real throughput of the selection pass over S3 (small columns only)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb

MANIFEST = Path(__file__).parents[2] / "data/spike/openalex-works-manifest.json"
HTTP = "https://openalex.s3.amazonaws.com/"
COLS = "id, publication_year, type, language, cited_by_count, is_retracted, primary_topic.field.id AS field"


def main() -> None:
    files = json.loads(MANIFEST.read_text())["files"]
    # Three large recent files: the realistic case for most of the snapshot's bytes.
    big = sorted(files, key=lambda f: -f["meta"]["content_length"])[:3]
    urls = [f["url"].replace("s3://openalex/", HTTP) for f in big]
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; SET threads = 8;")
    col_bytes = con.execute(
        "SELECT sum(total_compressed_size) FROM parquet_metadata(?) "
        "WHERE split_part(path_in_schema, ',', 1) IN "
        "('id','publication_year','type','language','cited_by_count','is_retracted','primary_topic')",
        [urls],
    ).fetchone()
    t = time.perf_counter()
    n, cs = con.execute(
        f"SELECT count(*), count(*) FILTER (WHERE field LIKE '%/17') FROM (SELECT {COLS} FROM read_parquet(?))",
        [urls],
    ).fetchone() or (0, 0)
    dt = time.perf_counter() - t
    mb = (col_bytes[0] if col_bytes else 0) / 1e6
    print(
        f"{len(urls)} files, {sum(f['meta']['content_length'] for f in big) / 1e9:.2f} GB total, "
        f"selection columns {mb:.0f} MB (upper bound; field is a sub-column)"
    )
    print(
        f"{n:,} rows in {dt:.1f} s -> {n / dt:,.0f} rows/s, {mb / dt:.1f} MB/s; CS (field 17): {cs:,}"
    )


if __name__ == "__main__":
    main()
