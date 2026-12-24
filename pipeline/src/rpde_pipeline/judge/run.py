"""Judging, end to end (plan step 3.6): `rpde <profile> judge <step>`.

queries → vectors → pool → judgements (both models, resumable) → agreement → audit
sample for the human labeller → κ against the human labels. Files go to `{out}/judge/`.
"""

from __future__ import annotations

import json
import logging
import os
import random
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from rpde_pipeline.judge import agreement, queries, umbrela
from rpde_pipeline.judge.ollama import JUDGES, Ollama

log = logging.getLogger(__name__)

AUDIT_SIZE = 300
AUDIT_SEED = 7


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _judged(path: Path) -> Iterator[dict[str, Any]]:
    """The judgement log, skipping lines a crash tore (those pairs are judged again)."""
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
                log.warning("%s line %d is torn; that pair is judged again", path.name, n)


def _end_with_newline(path: Path) -> None:
    """So the next append starts a new line after a write a crash cut short."""
    if path.exists() and path.stat().st_size:
        with path.open("rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")


def _write(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_queries(out: Path) -> Path:
    dest = out / "judge" / "queries.jsonl"
    queries.write(queries.build(out / "citctx" / "dev.jsonl", out / "docs.parquet"), dest)
    return dest


def make_pool(out: Path, site: Path) -> Path:
    from rpde_pipeline.ltr.data import embed, runner

    out, site = out.resolve(), site.resolve()
    j = out / "judge"
    runner("prepare", "--in", str(out), script="pool")
    n = embed(j / "queries.parsed.jsonl", j / "qvec.f4.npy")
    log.info("embedded %d judged queries", n)
    runner("run", "--in", str(out), "--site", str(site), script="pool")
    return j / "pool.jsonl"


def texts(docs: Path, wanted: set[int]) -> dict[int, tuple[str, str]]:
    t = pq.read_table(docs, columns=["doc_id", "title", "abstract"])
    out: dict[int, tuple[str, str]] = {}
    for d, ti, ab in zip(
        t.column("doc_id").to_pylist(),
        t.column("title").to_pylist(),
        t.column("abstract").to_pylist(),
        strict=True,
    ):
        if d in wanted:
            out[d] = (ti or "", ab or "")
    return out


def judgements_path(out: Path, model: str) -> Path:
    return out / "judge" / f"judgements.{model.replace(':', '_')}.jsonl"


def judge(out: Path, model: str, client: Ollama | None = None) -> int:
    """Judges every pool pair not yet in the model's cache; appends as it goes."""
    j = out / "judge"
    qtext = {r["qid"]: r["query"] for r in _rows(j / "queries.jsonl")}
    pool = list(_rows(j / "pool.jsonl"))
    cache = judgements_path(out, model)
    done = {(r["qid"], r["doc"]) for r in _judged(cache)}
    todo = [p for p in pool if (p["qid"], p["doc"]) not in done]
    docs = texts(out / "docs.parquet", {p["doc"] for p in todo})
    c = client or Ollama(model)
    cache.parent.mkdir(parents=True, exist_ok=True)
    _end_with_newline(cache)
    with cache.open("a", encoding="utf-8", newline="\n") as f:
        for i, p in enumerate(todo):
            title, abstract = docs[p["doc"]]
            g = c.judge(umbrela.prompt(qtext[p["qid"]], title, abstract))
            f.write(
                json.dumps({"qid": p["qid"], "doc": p["doc"], "M": g.m, "T": g.t, "O": g.o}) + "\n"
            )
            if (i + 1) % 200 == 0:
                f.flush()
                os.fsync(f.fileno())
                log.info("%s: %d / %d judged", model, i + 1, len(todo))
    return len(todo)


def grades(out: Path, model: str) -> dict[tuple[int, int], int]:
    return {(r["qid"], r["doc"]): int(r["O"]) for r in _judged(judgements_path(out, model))}


@dataclass(frozen=True, slots=True)
class Agreement:
    pairs: int
    kappa: float
    kappa_quadratic: float
    confusion: list[list[int]]


def compare(a: dict[tuple[int, int], int], b: dict[tuple[int, int], int]) -> Agreement:
    keys = sorted(a.keys() & b.keys())
    xa, xb = [a[k] for k in keys], [b[k] for k in keys]
    return Agreement(
        len(keys),
        agreement.cohen_kappa(xa, xb),
        agreement.cohen_kappa(xa, xb, "quadratic"),
        agreement.confusion(xa, xb).tolist(),
    )


def audit_sample(
    a: dict[tuple[int, int], int],
    b: dict[tuple[int, int], int],
    n: int = AUDIT_SIZE,
    seed: int = AUDIT_SEED,
) -> list[tuple[int, int]]:
    """`n` pairs judged by both models, balanced across the rounded mean grade 0..3 (pools are
    mostly grade 0, so a uniform sample would say little about the higher grades)."""
    rng = random.Random(seed)  # noqa: S311 - seeded, reproducible sampling; not security
    strata: dict[int, list[tuple[int, int]]] = {g: [] for g in range(4)}
    for k in sorted(a.keys() & b.keys()):
        strata[round((a[k] + b[k]) / 2 + 1e-9)].append(k)
    for v in strata.values():
        rng.shuffle(v)
    out: list[tuple[int, int]] = []
    per = n // 4
    for g in range(4):
        out += strata[g][:per]
    # Fill from the largest leftovers when a stratum is short.
    rest = [k for g in range(4) for k in strata[g][per:]]
    rng.shuffle(rest)
    out += rest[: n - len(out)]
    rng.shuffle(out)
    return out


def write_audit(out: Path, pairs: Sequence[tuple[int, int]]) -> Path:
    j = out / "judge"
    qtext = {r["qid"]: r["query"] for r in _rows(j / "queries.jsonl")}
    docs = texts(out / "docs.parquet", {d for _, d in pairs})
    rows = [
        {"id": f"{q}:{d}", "query": qtext[q], "title": docs[d][0], "abstract": docs[d][1]}
        for q, d in pairs
    ]
    _write(j / "audit.jsonl", rows)
    return j / "audit.jsonl"


def report(out: Path, models: Sequence[str] = JUDGES) -> dict[str, Any]:
    j = out / "judge"
    gs = {m: grades(out, m) for m in models}
    rep: dict[str, Any] = {"judges": list(models)}
    if len(models) == 2:
        rep["judge_vs_judge"] = asdict(compare(gs[models[0]], gs[models[1]]))
    human = {
        (int(r["id"].split(":")[0]), int(r["id"].split(":")[1])): int(r["grade"])
        for r in _rows(j / "human-labels.jsonl")
    }
    if human:
        rep["vs_human"] = {m: asdict(compare(gs[m], human)) for m in models}
    (j / "agreement.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep
