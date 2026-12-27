"""Merge new papers into the corpus without moving any existing one.

Existing papers keep their row, so their vectors and similar-paper lists stay valid (ADR-041);
new papers are appended. A new record of a paper we already have only fills its gaps, by the
same matching rules as a full build (`dedup.py`). Its text is never replaced, because the
stored vector was computed from it.

The corpus is streamed, and only the matched papers become Python objects.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from rpde_pipeline.corpus import MIN_ABSTRACT_SHARE, SCHEMA, QualityGateError, to_table
from rpde_pipeline.dedup import MIN_TITLE_KEY, deduplicate, merge_into, title_key
from rpde_pipeline.durable import replace_durably
from rpde_pipeline.normalize import Paper

log = logging.getLogger(__name__)

BATCH_ROWS = 65_536
#: Ids that name one paper, strongest first (the order `dedup` tries them in).
ID_FIELDS = ("openalex_id", "doi", "arxiv_id", "mag_id")
F16 = npt.NDArray[np.float16]


@dataclass(frozen=True)
class MergeResult:
    n_old: int
    appended: int
    matched: int
    vectors: F16  # of the appended papers, in row order


def _owners(corpus: Path, incoming: Sequence[Paper]) -> dict[str, dict[int | str, int]]:
    """For every id an incoming paper carries: the existing row that has it."""
    out: dict[str, dict[int | str, int]] = {}
    for name in ID_FIELDS:
        wanted = sorted({getattr(p, name) for p in incoming if getattr(p, name)})
        column = pq.read_table(corpus, columns=[name])[name]
        hit = pc.is_in(column, value_set=pa.array(wanted, SCHEMA.field(name).type))
        rows = np.flatnonzero(hit.to_numpy())
        owner: dict[int | str, int] = {}
        for row, value in zip(rows, column.take(pa.array(rows)).to_pylist(), strict=True):
            owner.setdefault(value, int(row))
        out[name] = owner
    return out


def _same_titles(corpus: Path, incoming: Sequence[Paper]) -> dict[str, list[tuple[int, int]]]:
    """(row, year) of the existing papers that share an incoming paper's normalised title."""
    wanted = {k for p in incoming if len(k := title_key(p.title)) >= MIN_TITLE_KEY}
    out: dict[str, list[tuple[int, int]]] = {}
    row = 0
    for batch in pq.ParquetFile(corpus).iter_batches(BATCH_ROWS, columns=["title", "year"]):
        titles, years = batch["title"].to_pylist(), batch["year"].to_pylist()
        for i, title in enumerate(titles):
            key = title_key(title)
            if key in wanted:
                out.setdefault(key, []).append((row + i, years[i]))
        row += len(titles)
    return out


def _match(
    p: Paper,
    owners: Mapping[str, Mapping[int | str, int]],
    titles: Mapping[str, Sequence[tuple[int, int]]],
) -> int | None:
    for name in ID_FIELDS:
        row = owners[name].get(getattr(p, name))
        if row is not None:
            return row
    for row, year in titles.get(title_key(p.title), ()):
        if not year or not p.year or abs(year - p.year) <= 1:
            return row
    return None


def find_rows(corpus: Path, papers: Sequence[Paper]) -> list[int | None]:
    """The existing row of each paper, or None when the corpus does not have it."""
    owners, titles = _owners(corpus, papers), _same_titles(corpus, papers)
    return [_match(p, owners, titles) for p in papers]


def _drop_foreign_ids(p: Paper, row: int, owners: Mapping[str, dict[int | str, int]]) -> None:
    """An id that belongs to another existing paper must not be copied into this one."""
    for name in ID_FIELDS:
        value = getattr(p, name)
        if value and owners[name].setdefault(value, row) != row:
            setattr(p, name, type(value)())


def merge_corpus(base: Path, incoming: Sequence[Paper], vectors: F16, out: Path) -> MergeResult:
    """Write `base` plus `incoming` (with their `vectors`) to `out`."""
    if len(incoming) != len(vectors):
        raise ValueError("one vector per new paper is required")
    vector_of = {id(p): i for i, p in enumerate(incoming)}
    unique, _ = deduplicate([p for p in incoming if p.title])
    owners, titles = _owners(base, unique), _same_titles(base, unique)
    updates: dict[int, list[Paper]] = {}
    new: list[Paper] = []
    for p in unique:
        row = _match(p, owners, titles)
        if row is None:
            new.append(p)
        else:
            _drop_foreign_ids(p, row, owners)
            updates.setdefault(row, []).append(p)

    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    n_old = 0
    with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
        for batch in pq.ParquetFile(base).iter_batches(BATCH_ROWS):
            table = pa.Table.from_batches([batch]).select(SCHEMA.names).cast(SCHEMA)
            writer.write_table(_updated(table, n_old, updates))
            n_old += len(batch)
        if new:
            writer.write_table(to_table(new))
    replace_durably(tmp, out)
    log.info("merged: %d new papers, %d already known", len(new), len(unique) - len(new))
    keep = np.array([vector_of[id(p)] for p in new], dtype=np.int64)
    return MergeResult(n_old, len(new), len(unique) - len(new), vectors[keep])


def _updated(table: pa.Table, start: int, updates: Mapping[int, Iterable[Paper]]) -> pa.Table:
    rows = sorted(r - start for r in updates if start <= r < start + len(table))
    if not rows:
        return table
    parts: list[pa.Table] = []
    at = 0
    for r in rows:
        paper = Paper(**table.slice(r, 1).to_pylist()[0])
        for dup in updates[start + r]:
            merge_into(paper, dup)
        parts += [table.slice(at, r - at), to_table([paper])]
        at = r + 1
    return pa.concat_tables([*parts, table.slice(at)])


def append_vectors(base: Path, new: F16, out: Path) -> None:
    """`base` followed by `new`, copied in blocks (the full matrix is over 2 GB)."""
    old = np.load(base, mmap_mode="r")
    tmp = out.with_name(out.name + ".tmp")
    m = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.float16, shape=(len(old) + len(new), old.shape[1])
    )
    for lo in range(0, len(old), BATCH_ROWS):
        block = old[lo : lo + BATCH_ROWS]  # the last one is shorter
        m[lo : lo + len(block)] = block
    m[len(old) :] = new
    m.flush()
    del m
    replace_durably(tmp, out)


def check_merge(base: Path, merged: Path, r: MergeResult) -> None:
    """The doc 05 §10 gates, plus: every existing paper is still in its row with its text."""
    problems = []
    n = pq.read_metadata(merged).num_rows
    if n != r.n_old + r.appended:
        problems.append(f"{n} rows, expected {r.n_old + r.appended}")
    for name in ("title", "abstract"):
        old = pq.read_table(base, columns=[name])[name]
        now = pq.read_table(merged, columns=[name])[name].slice(0, r.n_old)
        same = pc.or_(pc.equal(old, now), pc.equal(old, ""))  # a gap may have been filled
        if not pc.all(same).as_py():
            problems.append(f"an existing paper's {name} changed")
        if name == "abstract":
            column = pq.read_table(merged, columns=[name])[name]
            share = pc.sum(pc.not_equal(column, "")).as_py() / max(n, 1)
            if share < MIN_ABSTRACT_SHARE:
                problems.append(f"abstract share {share:.3f} < {MIN_ABSTRACT_SHARE}")
    for name in ("doi", "arxiv_id"):
        ids = pq.read_table(merged, columns=[name])[name]
        ids = ids.filter(pc.not_equal(ids, ""))
        if pc.count_distinct(ids).as_py() != len(ids):
            problems.append(f"duplicate {name}")
    if problems:
        raise QualityGateError("; ".join(problems))
