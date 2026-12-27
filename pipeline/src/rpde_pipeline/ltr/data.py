"""LTR training data for a corpus profile: `rpde {sample,full} ltr data`.

1. `map_queries`  CitCtx queries (OpenAlex-id grades) → base doc ids of the built index
2. `ltr.ts prepare` the production query parser (dense text, class)
3. `embed`         the production embedder with its query prompt, on the local GPU
4. `ltr.ts dump`   retrieve + RRF + the production feature extractor → .npy matrices

LitSearch is never used here: it stays test-only (doc 08 §2).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from rpde_pipeline.config import REPO
from rpde_pipeline.embed import EMBEDDER, matrix_tag, write_tag

log = logging.getLogger(__name__)

SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class MapStats:
    queries_in: int
    queries_out: int
    #: Grade-3 targets not in the index (the corpus changed since citctx was built).
    targets_missing: int


def doc_ids_by_openalex(docs_parquet: Path) -> dict[int, int]:
    t = pq.read_table(docs_parquet, columns=["doc_id", "openalex_id"])
    ids: dict[int, int] = {}
    for doc, w in zip(
        t.column("doc_id").to_pylist(), t.column("openalex_id").to_pylist(), strict=True
    ):
        if w:
            if w in ids:
                raise RuntimeError(f"W{w} maps to two documents")
            ids[int(w)] = int(doc)
    return ids


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def map_queries(src: Path, dest: Path, doc_of: dict[int, int]) -> MapStats:
    """Rewrites grades onto doc ids; drops queries left without a grade-3 target.

    The dump stores (qid, doc) pairs as int32, so each kept query gets a dense integer `qid`
    (0, 1, 2, … in file order); the source id (CitCtx: a hex string) is kept as `key`."""
    n_in = n_out = missing = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for row in _rows(src):
            n_in += 1
            grades: dict[str, int] = {}
            for w, g in row["grades"].items():
                doc = doc_of.get(int(str(w).removeprefix("W")))
                if doc is None:
                    missing += g == 3
                    continue
                grades[str(doc)] = int(g)
            if 3 not in grades.values():
                continue
            out = {
                "qid": n_out,
                "key": str(row["qid"]),
                "split": row["split"],
                "query": row["text"],
                "grades": grades,
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            n_out += 1
    return MapStats(n_in, n_out, missing)


def runner(*args: str, script: str = "ltr") -> None:
    """Runs an @rpde/eval-runner script (`ltr`, `pool`) with fixed arguments."""
    pnpm = shutil.which("pnpm")
    if pnpm is None:
        raise SystemExit("pnpm is not on PATH (needed for tools/eval-runner)")
    cmd = [pnpm, "--filter", "@rpde/eval-runner", script, *args]
    log.info("running %s", " ".join(cmd[1:]))
    subprocess.run(cmd, cwd=REPO, check=True)  # noqa: S603 - fixed argv, no shell


def query_tag() -> dict[str, Any]:
    return matrix_tag(EMBEDDER.hf_name, EMBEDDER.dim, EMBEDDER.query_prompt)


def embed(parsed: Path, out: Path) -> int:
    """The production embedder on each query's dense text, as the Worker sends it. Always
    recomputed (about a minute for 50k short queries): a cache keyed on the model alone
    would not notice changed query texts."""
    from rpde_pipeline.embed import BATCH, load_model

    rows = list(_rows(parsed))
    texts = [r["dense_text"] or r["query"] for r in rows]
    model = load_model(EMBEDDER.hf_name)
    kw: dict[str, Any] = {"prompt_name": EMBEDDER.query_prompt} if EMBEDDER.query_prompt else {}
    vecs = np.asarray(
        model.encode(
            texts,
            batch_size=BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            **kw,
        ),
        dtype=np.float32,
    )
    write_tag(out, query_tag())
    np.save(out, vecs)
    return len(texts)


def build(out: Path, site: Path, splits: tuple[str, ...] = SPLITS) -> Path:
    # The runner resolves paths from its own package directory: pass absolute ones.
    out, site = out.resolve(), site.resolve()
    ltr = out / "ltr"
    doc_of = doc_ids_by_openalex(out / "docs.parquet")
    for split in splits:
        stats = map_queries(
            out / "citctx" / f"{split}.jsonl", ltr / f"{split}.queries.jsonl", doc_of
        )
        log.info(
            "%s: %d of %d queries have their cited paper in the index (%d targets missing)",
            split,
            stats.queries_out,
            stats.queries_in,
            stats.targets_missing,
        )
        dump_split(out, site, split)
    return ltr


def dump_split(out: Path, site: Path, split: str) -> None:
    """`ltr/{split}.queries.jsonl` → parsed queries, query vectors, feature matrices."""
    out, site = out.resolve(), site.resolve()
    ltr = out / "ltr"
    runner("prepare", "--in", str(out), "--split", split)
    n = embed(ltr / f"{split}.parsed.jsonl", ltr / f"{split}.qvec.f4.npy")
    log.info("%s: %d query vectors", split, n)
    runner("dump", "--in", str(out), "--site", str(site), "--split", split)
