"""LitSearch (Ajith et al., EMNLP 2024): 597 literature-search queries over a 64,183-paper
corpus, from Hugging Face `princeton-nlp/LitSearch`. The corpus is derived from S2ORC
(ODC-By 1.0): the deployed site must credit Semantic Scholar / S2ORC and LitSearch.

Only the columns we use are read (DuckDB projects Parquet columns over HTTP), so the
~2.5 GB `full_paper` and S2ORC `content` columns are never downloaded.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import httpx

from rpde_pipeline.config import RAW_LITSEARCH

HF = "hf://datasets/princeton-nlp/LitSearch@~parquet"
HF_API = "https://huggingface.co/api/datasets/princeton-nlp/LitSearch/parquet"


def _connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    return con


S2ORC_FILES = 8  # corpus_s2orc/full/0.parquet … 7.parquet


def _fetch(url: str, dest: Path) -> None:
    """Download one file with a single streamed GET (resumable at file granularity)."""
    tmp = dest.with_suffix(".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=600) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(1 << 20):
                fh.write(chunk)
    tmp.replace(dest)


def _externalids(con: duckdb.DuckDBPyConnection, out_dir: Path, force: bool) -> Path:
    """DOI / arXiv / MAG / ACL ids and year from S2ORC.

    Hugging Face rate-limits anonymous clients to ~100 requests per 5 minutes, and remote
    Parquet projection costs many range requests per file. Downloading each file whole is one
    request per file (~1.6 GB in total); we project the columns locally and delete the files.
    """
    path = out_dir / "externalids.parquet"
    if path.exists() and not force:
        return path
    raw = out_dir / "s2orc"
    raw.mkdir(exist_ok=True)
    files = []
    for i in range(S2ORC_FILES):
        dest = raw / f"{i}.parquet"
        files.append(dest)
        if not dest.exists():
            _fetch(f"{HF_API}/corpus_s2orc/full/{i}.parquet", dest)
    listed = ", ".join(f"'{p.as_posix()}'" for p in files)
    con.execute(
        f"COPY (SELECT corpusid, externalids.doi AS doi, externalids.arxiv AS arxiv, "
        f"externalids.mag AS mag, externalids.acl AS acl, CAST(year AS INTEGER) AS year "
        f"FROM read_parquet([{listed}]) ORDER BY corpusid) "
        f"TO '{path.as_posix()}' (FORMAT parquet, COMPRESSION zstd)"
    )
    for p in files:
        p.unlink()
    raw.rmdir()
    return path


def download(out_dir: Path = RAW_LITSEARCH, force: bool = False) -> dict[str, Path]:
    """Fetch queries, corpus (title/abstract/citations) and external ids. Idempotent."""
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        "queries": (
            f"SELECT query_set, query, specificity, quality, corpusids "
            f"FROM read_parquet('{HF}/query/full/*.parquet')"
        ),
        "corpus": (
            f"SELECT corpusid, title, abstract, citations "
            f"FROM read_parquet('{HF}/corpus_clean/full/*.parquet')"
        ),
    }
    paths: dict[str, Path] = {}
    con = _connect()
    paths["externalids"] = _externalids(con, out_dir, force)
    for name, query in targets.items():
        path = out_dir / f"{name}.parquet"
        paths[name] = path
        if path.exists() and not force:
            continue
        tmp = path.with_suffix(".tmp")
        con.execute(f"COPY ({query}) TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
        tmp.replace(path)
    return paths
