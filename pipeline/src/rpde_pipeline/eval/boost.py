"""Choosing and gating the citation boost (ADR-047): `rpde full boost pool|tune|gate`.

`boost.ts` writes every query's candidates with the ranker's scores and two citation signals.
Here each (signal, beta) is applied to them exactly as `packages/ranking/src/prior.ts` does,
and scored two ways:

* **known-paper searches** (`gen/`): the share that find their source paper in the top 10.
  The `cited` group's plain mean is the citation-weighted success; the levels show whether
  little-cited papers lose.
* **graded queries** (`judge/`): nDCG@10 on the AI judge's topic grades, which must not fall.

The rules were fixed before any result was seen:

* *choice* (tuning split, graded dev): the best citation-weighted success among settings whose
  graded nDCG@10 falls by at most `DEV_LOSS`; ties go to the smaller beta.
* *ship gate* (confirming split, graded test), run once: see `gate`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.eval.metrics import randomization_test
from rpde_pipeline.judge import known
from rpde_pipeline.judge.jsonlog import read_log
from rpde_pipeline.judge.run import judgements_path
from rpde_pipeline.ltr.train import dcg_gain

log = logging.getLogger(__name__)

JUDGE = "qwen3:8b"
SIGNALS = ("cites",)
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
RATIOS = ("1", "0.5", "0.25")
K = 10
#: Papers graded per training query, from the merged order and from the ranker's.
TRAIN_DEPTH = 20
#: The paper a query was written from has at least this grade (as in ltr/judged.py).
SOURCE_MIN_GRADE = 2
LEVELS = 15  # prior.ts PRIOR_LEVELS - 1
MIN_SPREAD = 1e-9  # blend.ts

DEV_LOSS = 0.005
ALPHA = 0.05
TEST_LOSS = 0.01
LOW_LEVELS = (0, 1)
LOW_KNOWN_LOSS = 0.02


@dataclass(frozen=True, slots=True)
class Candidates:
    qid: int
    ids: np.ndarray
    model: np.ndarray
    signal: dict[str, np.ndarray]
    tops: tuple[int, ...]  # each engine's own top 10, for the judging pool


@dataclass(frozen=True, slots=True, order=True)
class Setting:
    beta: float
    signal: str = SIGNALS[0]
    ratio: str = "1"


def load(path: Path) -> dict[int, Candidates]:
    return {
        int(r["qid"]): Candidates(
            int(r["qid"]),
            np.asarray(r["ids"], dtype=np.int64),
            np.asarray(r["model"], dtype=np.float64),
            {s: np.asarray(r[s], dtype=np.float64) for s in SIGNALS},
            (*r["lex"], *r["dense"]),
        )
        for r in read_log(path)
    }


def order(c: Candidates, signal: str, beta: float) -> np.ndarray:
    """Doc ids in the boosted order; ties keep the fused order (prior.ts, ltr.ts)."""
    m = c.model
    sd = float(m.std()) if m.size else 0.0
    z = (m - m.mean()) / sd if sd >= MIN_SPREAD else np.zeros_like(m)
    s = z + beta * c.signal[signal] / LEVELS
    return c.ids[np.lexsort((np.arange(m.size), -s))]


def settings(ratios: Sequence[str] = RATIOS) -> list[Setting]:
    out = [Setting(0.0, SIGNALS[0], r) for r in ratios]
    return out + [Setting(b, s, r) for r in ratios for s in SIGNALS for b in BETAS if b > 0]


def dump_path(out: Path, query_set: str, ratio: str) -> Path:
    return out / query_set / f"boost.r{ratio}.jsonl"


def dump(out: Path, site: Path, ratios: Sequence[str] = RATIOS) -> None:
    """Embeds both query sets, then runs the searches once per surname ratio, in parallel."""
    from concurrent.futures import ThreadPoolExecutor

    from rpde_pipeline.ltr.data import embed, runner

    for s in ("gen", "judge"):
        runner("prepare", "--in", str(out.resolve()), "--set", s, script="pool")
        embed(out / s / "queries.parsed.jsonl", out / s / "qvec.f4.npy")

    def one(job: tuple[str, str]) -> None:
        s, ratio = job
        args = ("--in", str(out.resolve()), "--site", str(site.resolve()))
        runner(*args, "--set", s, "--ratio", ratio, script="boost")

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, [(s, r) for s in ("gen", "judge") for r in ratios]))


def write_pool(out: Path, ratios: Sequence[str] = RATIOS) -> int:
    """The graded queries' pool: the top 10 of every setting and of both engines, so no
    setting is marked down for papers nobody graded. Training queries go deeper, because
    the ranker learns from papers it should move down too."""
    pairs: dict[tuple[int, int], None] = {}
    rows = read_log(out / "judge" / "queries.jsonl")
    train = {int(r["qid"]) for r in rows if r["split"] == "train"}
    for ratio in ratios:
        for c in load(dump_path(out, "judge", ratio)).values():
            for st in settings((ratio,)):
                pairs.update({(c.qid, int(d)): None for d in order(c, st.signal, st.beta)[:K]})
            if c.qid in train:
                pairs.update({(c.qid, int(d)): None for d in c.ids[:TRAIN_DEPTH]})
                pairs.update({(c.qid, int(d)): None for d in order(c, SIGNALS[0], 0)[:TRAIN_DEPTH]})
            pairs.update({(c.qid, int(d)): None for d in c.tops})
    with (out / "judge" / "pool.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for q, d in pairs:
            f.write(json.dumps({"qid": q, "doc": d}) + "\n")
    return len(pairs)


def source_of(row: dict[str, Any]) -> int:
    return int(str(row["source"]).removeprefix("doc:"))


def write_set(
    dest: Path, name: str, rows: Sequence[dict[str, Any]], grades: Sequence[dict[int, int]]
) -> None:
    """One named query set as the evaluation runner reads it."""
    dest.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({**r, "grades": g}, ensure_ascii=False) + "\n"
        for r, g in zip(rows, grades, strict=True)
    ]
    for kind in ("queries", "parsed"):
        (dest / f"{name}.{kind}.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")


def rerank_sets(out: Path) -> None:
    """The graded queries as the `judged-dev` and `judged-test` sets `rpde full rerank` reads.
    Call it again after grading, so the sets carry the new grades."""
    rows = list(read_log(out / "judge" / "queries.parsed.jsonl"))
    vec = np.load(out / "judge" / "qvec.f4.npy", mmap_mode="r")
    if len(rows) != len(vec):
        raise RuntimeError(f"{len(vec)} vectors for {len(rows)} graded queries")
    dest = out / "ltr"
    for split in ("dev", "test", "train"):
        name, at = f"judged-{split}", [i for i, r in enumerate(rows) if r["split"] == split]
        q = _queries([rows[i] for i in at], grades_by_query(out))
        write_set(dest, name, [rows[i] for i in at], q.grades)
        np.save(dest / f"{name}.qvec.f4.npy", np.asarray(vec[at], dtype=np.float32))


def add_pages(out: Path, site: Path) -> int:
    """Adds the first page the built index serves to the judging pool: the reranker moves
    papers from the second ten into the first. Returns how many pairs were new."""
    from rpde_pipeline.eval import rerank

    rerank_sets(out)
    path = out / "judge" / "pool.jsonl"
    have = {(int(r["qid"]), int(r["doc"])) for r in read_log(path)}
    new: dict[tuple[int, int], None] = {}
    for split in ("judged-dev", "judged-test"):
        for q in rerank.read_lists(rerank.make_lists(out, site, split)):
            new.update({(q.qid, d): None for d in q.docs[: len(q.ltr)] if (q.qid, d) not in have})
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps({"qid": q, "doc": d}) + "\n" for q, d in new)
    return len(new)


def ndcg(ids: np.ndarray, grades: dict[int, int]) -> float:
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    ideal = np.sort(np.fromiter(grades.values(), dtype=np.float64))[::-1][:K]
    best = float(dcg_gain(ideal) @ disc[: ideal.size])
    if best == 0:
        return 0.0
    got = np.array([grades.get(int(d), 0) for d in ids[:K]], dtype=np.float64)
    return float(dcg_gain(got) @ disc[: got.size]) / best


@dataclass(frozen=True, slots=True)
class Queries:
    """One split: its query ids, groups, and the answer or grades of each."""

    qids: tuple[int, ...]
    bucket: np.ndarray
    cls: tuple[str, ...]
    source: tuple[int, ...]
    grades: tuple[dict[int, int], ...] = ()

    def score(self, cands: dict[int, Candidates], st: Setting) -> np.ndarray:
        out = np.zeros(len(self.qids))
        for i, q in enumerate(self.qids):
            top = order(cands[q], st.signal, st.beta)
            hit = float(self.source[i] in top[:K].tolist())
            out[i] = ndcg(top, self.grades[i]) if self.grades else hit
        return out


def _queries(rows: Sequence[dict[str, Any]], grades: dict[int, dict[int, int]] | None) -> Queries:
    src = tuple(source_of(r) for r in rows)
    qids = tuple(int(r["qid"]) for r in rows)
    g: tuple[dict[int, int], ...] = ()
    if grades is not None:
        g = tuple(
            {**grades.get(q, {}), s: max(grades.get(q, {}).get(s, 0), SOURCE_MIN_GRADE)}
            for q, s in zip(qids, src, strict=True)
        )
    bucket = np.array([int(r["bucket"]) for r in rows], dtype=np.int64)
    return Queries(qids, bucket, tuple(str(r["cls"]) for r in rows), src, g)


def known_split(out: Path, split: str) -> Queries:
    rows = list(read_log(out / "gen" / "queries.jsonl"))
    of = known.split_of(rows)
    return _queries([r for r in rows if of[int(r["qid"])] == split], None)


def known_all(out: Path) -> Queries:
    return _queries(list(read_log(out / "gen" / "queries.jsonl")), None)


def grades_by_query(out: Path) -> dict[int, dict[int, int]]:
    grades: dict[int, dict[int, int]] = {}
    for r in read_log(judgements_path(out, JUDGE)):
        grades.setdefault(int(r["qid"]), {})[int(r["doc"])] = int(r["O"])
    return grades


def graded_split(out: Path, split: str) -> Queries:
    grades = grades_by_query(out)
    rows = [r for r in read_log(out / "judge" / "queries.jsonl") if r["split"] == split]
    q = _queries(rows, grades)
    pooled: dict[int, set[int]] = {}
    for r in read_log(out / "judge" / "pool.jsonl"):
        pooled.setdefault(int(r["qid"]), set()).add(int(r["doc"]))
    missing = sum(len(pooled[i] - grades.get(i, {}).keys()) for i in q.qids)
    if missing:
        raise RuntimeError(f"{missing} pooled papers of the {split} queries have no grade yet")
    return q


def choose(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The fixed rule: best weighted success with graded nDCG@10 at most DEV_LOSS below the
    row with the same surname ratio and no boost."""
    base = {r["ratio"]: r["graded"] for r in rows if r["beta"] == 0}
    ok = [r for r in rows if r["graded"] >= base[r["ratio"]] - DEV_LOSS]
    return max(ok, key=lambda r: (r["cited"], -r["beta"], r["graded"]))


def tune(out: Path, ratios: Sequence[str] = RATIOS) -> dict[str, Any]:
    kq, gq = known_split(out, known.TUNE), graded_split(out, "dev")
    author = np.array([c == "author" for c in kq.cls])
    low = np.isin(kq.bucket, LOW_LEVELS)
    cited = kq.bucket == known.CITED
    rows: list[dict[str, Any]] = []
    for ratio in ratios:
        kc, gc = load(dump_path(out, "gen", ratio)), load(dump_path(out, "judge", ratio))
        for st in settings((ratio,)):
            k, g = kq.score(kc, st), gq.score(gc, st)
            rows.append(
                {
                    "ratio": ratio,
                    "signal": st.signal,
                    "beta": st.beta,
                    "cited": float(k[cited].mean()),
                    "levels": [float(k[kq.bucket == b].mean()) for b in range(known.CITED)],
                    "low": float(k[low].mean()),
                    "author": float(k[author].mean()),
                    "graded": float(g.mean()),
                }
            )
    report = {
        "known": len(kq.qids),
        "graded": len(gq.qids),
        "chosen": choose(rows),
        "rows": rows,
    }
    (out / "boost-tune.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def verdict(
    out: Path,
    st: Setting,
    known_new: dict[int, Candidates],
    graded_new: dict[int, Candidates],
    known_set: tuple[Queries, dict[int, Candidates]] | None = None,
) -> dict[str, Any]:
    """The ship gate on the held-out sets, against today's order (no boost, ratio 1).
    `known_set`: other known-paper searches than the first confirming split, with today's
    candidates for them."""
    now = Setting(0.0)
    gq = graded_split(out, "test")
    kq, known_now = known_set or (
        known_split(out, known.CONFIRM),
        load(dump_path(out, "gen", now.ratio)),
    )
    k0 = kq.score(known_now, now)
    g0 = gq.score(load(dump_path(out, "judge", now.ratio)), now)
    k1, g1 = kq.score(known_new, st), gq.score(graded_new, st)
    cited, klow = kq.bucket == known.CITED, np.isin(kq.bucket, LOW_LEVELS)
    glow = np.isin(gq.bucket, LOW_LEVELS)

    def pair(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        p = randomization_test(a, b)
        return {"n": int(a.size), "before": float(a.mean()), "after": float(b.mean()), "p": p}

    r = {
        "known_cited": pair(k0[cited], k1[cited]),
        "known_low": pair(k0[klow], k1[klow]),
        "graded": pair(g0, g1),
        "graded_low": pair(g0[glow], g1[glow]),
    }

    def gain(name: str) -> float:
        return float(r[name]["after"] - r[name]["before"])

    checks = {
        "known_cited improves": gain("known_cited") > 0 and r["known_cited"]["p"] < ALPHA,
        "graded not worse": gain("graded") >= -TEST_LOSS
        and not (gain("graded") < 0 and r["graded"]["p"] < ALPHA),
        "little-cited known papers": gain("known_low") >= -LOW_KNOWN_LOSS,
        "little-cited graded": gain("graded_low") >= -TEST_LOSS,
    }
    levels = [
        {"level": b, **pair(k0[kq.bucket == b], k1[kq.bucket == b])}
        for b in range(known.CITED)
        if (kq.bucket == b).any()
    ]
    return {"passed": all(checks.values()), "checks": checks, **r, "known_levels": levels}


def gate(out: Path, st: Setting) -> dict[str, Any]:
    """The gate for the current ranker with a boost."""
    known_new, graded_new = (load(dump_path(out, n, st.ratio)) for n in ("gen", "judge"))
    report = {
        "setting": {"beta": st.beta, "signal": st.signal, "ratio": st.ratio},
        **verdict(out, st, known_new, graded_new),
    }
    (out / "boost-gate.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report
