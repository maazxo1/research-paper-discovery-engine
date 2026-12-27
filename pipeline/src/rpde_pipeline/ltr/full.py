"""Retraining the ranker on the full index after the first boost failed its gate (ADR-047).

`rpde full ltr full-data`, `full-fit`, `rpde full judge run` (the new models' top papers),
then `full-tune`, and `full-gate` once.

**Data.** The sample's judged queries, pooled and graded again on the full index, plus the
known-paper *tuning* searches, whose one relevant paper is the paper they were written from.
Topic grades cannot show which of many on-topic papers people look for; those searches can.
Every citation feature may only raise a score.

**Candidates** (fixed before any result): the current ranker, and four retrained ones (see
`CANDIDATES`), each followed by the citation boost at every strength in `boost.BETAS`.

**Choice.** The rule of `eval/boost.py`: the best citation-weighted success@10 on the tuning
searches among settings whose graded-dev nDCG@10 falls at most `boost.DEV_LOSS` below today's
order; ties go to the smaller boost. A model trained on the tuning searches is scored on them
by cross-validation: no search is ranked by a model that saw it.

**Gate.** `boost.verdict` on the confirming searches and graded-test, against today's order.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.config import AS_OF_YEAR
from rpde_pipeline.eval import boost
from rpde_pipeline.judge import known
from rpde_pipeline.judge.jsonlog import read_log
from rpde_pipeline.ltr import export, train
from rpde_pipeline.ltr.judged import OVERRIDES, concat, sensible
from rpde_pipeline.ltr.run import hidden, slug

log = logging.getLogger(__name__)

KNOWN_SETS = {known.TUNE: "known-tune", known.CONFIRM: "known-confirm"}
GRADED_SETS = ("judged-train", "judged-dev", "judged-test")
FOLDS = 5
#: Citation features: more citations may only raise a score (as Semantic Scholar's ranker).
CITATION = train.GROUPS["citation graph"]
#: Features the Worker does not load for ranking (ADR-049): no candidate may learn from them.
NOT_SERVED = frozenset({"velocity", "citerank_p", "pagerank_p", "cite_pctl_age", "venue_prior"})
CURRENT = "current"
#: The surname rule the first round chose; every candidate is searched with it.
RATIO = "0.25"


@dataclass(frozen=True, slots=True)
class Candidate:
    name: str
    #: Total weight of the known-paper searches relative to the graded queries; 0: not used.
    known_share: float
    hide_citations: bool = False


CANDIDATES = (
    Candidate("graded, no citation features", 0.0, hide_citations=True),
    Candidate("graded", 0.0),
    Candidate("graded + known 0.5", 0.5),
    Candidate("graded + known 1", 1.0),
)


# ---- data ----------------------------------------------------------------------------------


def write_sets(out: Path) -> None:
    """The query files `ltr.ts dump` reads, for the graded and the known-paper searches."""
    boost.rerank_sets(out)
    rows = list(read_log(out / "gen" / "queries.parsed.jsonl"))
    vec = np.load(out / "gen" / "qvec.f4.npy", mmap_mode="r")
    if len(rows) != len(vec):
        raise RuntimeError(f"{len(vec)} vectors for {len(rows)} known-paper searches")
    split = known.split_of(rows)
    for part, name in KNOWN_SETS.items():
        at = [i for i, r in enumerate(rows) if split[int(r["qid"])] == part]
        boost.write_set(
            out / "ltr", name, [rows[i] for i in at], [{boost.source_of(rows[i]): 3} for i in at]
        )
        np.save(out / "ltr" / f"{name}.qvec.f4.npy", np.asarray(vec[at], dtype=np.float32))


def dump(out: Path, site: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from rpde_pipeline.ltr.data import runner

    write_sets(out)

    def one(name: str) -> None:
        runner("dump", "--in", str(out.resolve()), "--site", str(site.resolve()), "--split", name)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, (*GRADED_SETS, *KNOWN_SETS.values())))


# ---- splits --------------------------------------------------------------------------------


def take(s: train.Split, queries: np.ndarray) -> train.Split:
    """The split restricted to some of its queries (a mask over `s.sizes`)."""
    rows = np.repeat(queries, s.sizes)
    rel = tuple(r for r, k in zip(s.relevant, queries.tolist(), strict=True) if k)
    return train.Split(
        s.x[rows], s.qid[rows], s.doc[rows], s.y[rows], s.sizes[queries], s.idcg[queries], rel
    )


def informative(s: train.Split, grades: dict[int, dict[int, int]]) -> train.Split:
    """Drops training queries whose grades are all relevant or all not (judged.sensible)."""
    return take(s, np.array([sensible(grades[int(q)]) for q in first(s.qid, s)]))


def first(rows: np.ndarray, s: train.Split) -> np.ndarray:
    return rows[np.concatenate([[0], np.cumsum(s.sizes)[:-1]]).astype(np.int64)]


def candidates_of(
    s: train.Split, scores: np.ndarray, features: Sequence[str]
) -> dict[int, boost.Candidates]:
    """Per query, what `eval/boost.py` ranks: the pool, the model's scores, citation levels."""
    cites = s.x[:, features.index("cites_log")]
    if not np.isfinite(cites).all():
        raise RuntimeError("a candidate has no citation data")
    level = np.floor(cites * boost.LEVELS / 255 + 0.5)  # priorLevel (packages/ranking)
    out: dict[int, boost.Candidates] = {}
    start = 0
    for q, n in zip(first(s.qid, s).tolist(), s.sizes.tolist(), strict=True):
        at = slice(start, start + n)
        out[int(q)] = boost.Candidates(
            int(q), s.doc[at], scores[at].astype(np.float64), {"cites": level[at]}, ()
        )
        start += n
    return out


@dataclass(frozen=True)
class Data:
    features: list[str]
    sets: dict[str, train.Split]

    @staticmethod
    def load(out: Path) -> Data:
        features, _ = train.feature_spec()
        ltr = out / "ltr"
        sets = {}
        for n in (*GRADED_SETS, *KNOWN_SETS.values()):
            meta = json.loads((ltr / f"{n}.dump.json").read_text(encoding="utf-8"))
            if meta["as_of_year"] != AS_OF_YEAR:
                raise RuntimeError(f"{n} was dumped as of {meta['as_of_year']}, not {AS_OF_YEAR}")
            sets[n] = hidden(train.load_split(ltr, n, features), features, NOT_SERVED)
        sets["judged-train"] = informative(sets["judged-train"], boost.grades_by_query(out))
        return Data(features, sets)


# ---- training ------------------------------------------------------------------------------


def fit(d: Data, c: Candidate, extra: train.Split | None) -> train.Trained:
    """`extra`: the known-paper searches this model may learn from."""
    _, monotone = train.feature_spec()
    tr, dev = d.sets["judged-train"], d.sets["judged-dev"]
    w = np.ones(len(tr.sizes))
    if c.known_share > 0:
        if extra is None:
            raise ValueError(f"{c.name} needs known-paper searches")
        share = c.known_share * len(tr.sizes) / len(extra.sizes)
        tr, w = concat(tr, extra), np.concatenate([w, np.full(len(extra.sizes), share)])
    if c.hide_citations:
        hide = frozenset(CITATION)
        tr, dev = hidden(tr, d.features, hide), hidden(dev, d.features, hide)
    return train.fit(
        tr,
        dev,
        d.features,
        [*{*monotone, *CITATION}],
        weights=(w, np.ones(len(dev.sizes))),
        overrides=OVERRIDES,
    )


def folds(n: int, seed: int = known.SEED) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n) % FOLDS


def tuning_scores(d: Data, c: Candidate, final: train.Trained) -> np.ndarray:
    """Scores of the tuning searches by models that never saw them."""
    s = d.sets[KNOWN_SETS[known.TUNE]]
    if c.known_share == 0:
        return train.predict(final, s, d.features)
    fold = folds(len(s.sizes))
    out = np.empty(len(s.y))
    for k in range(FOLDS):
        held = fold == k
        t = fit(d, c, take(s, ~held))
        out[np.repeat(held, s.sizes)] = train.predict(t, take(s, held), d.features)
    return out


def model_dir(out: Path, name: str) -> Path:
    return out / "ltr" / "full-candidates" / slug(name)


def model_scores(out: Path, name: str, s: train.Split) -> np.ndarray:
    import lightgbm as lgb

    b = lgb.Booster(model_file=str(model_dir(out, name) / "booster.txt"))
    return np.asarray(b.predict(s.x, raw_score=True))


def fit_all(out: Path) -> int:
    """Trains the candidates, stores them, and adds the top papers they give the dev and test
    queries to the judging pool, so no model is marked down for papers nobody graded.
    Returns how many pairs are new."""
    write_sets(out)  # the grades as they are now
    d = Data.load(out)
    ks, dev = d.sets[KNOWN_SETS[known.TUNE]], d.sets["judged-dev"]
    rng = np.random.default_rng(3)
    sample = dev.x[rng.choice(len(dev.y), size=min(10_000, len(dev.y)), replace=False)]
    path = out / "judge" / "pool.jsonl"
    have = {(int(r["qid"]), int(r["doc"])) for r in read_log(path)}
    new: dict[tuple[int, int], None] = {}
    for c in CANDIDATES:
        t = fit(d, c, ks if c.known_share > 0 else None)
        dest = model_dir(out, c.name)
        meta: dict[str, Any] = {
            "trained_on": "graded queries on the full index (ADR-047)",
            "candidate": c.name,
        }
        meta["gain_share"] = train.gain_by_group(t)
        export.export(t, d.features, AS_OF_YEAR, sample, dest, meta)
        t.booster.save_model(str(dest / "booster.txt"), num_iteration=t.best_iteration)
        np.save(dest / "tuning.f8.npy", tuning_scores(d, c, t))
        for name in ("judged-dev", "judged-test"):
            s = d.sets[name]
            for q, cand in candidates_of(s, model_scores(out, c.name, s), d.features).items():
                for b in boost.BETAS:
                    top = boost.order(cand, "cites", b)[: boost.K].tolist()
                    new.update({(q, x): None for x in top if (q, x) not in have})
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps({"qid": q, "doc": x}) + "\n" for q, x in new)
    return len(new)


def tune(out: Path) -> dict[str, Any]:
    d = Data.load(out)
    kq, gq = boost.known_split(out, known.TUNE), boost.graded_split(out, "dev")
    cited = kq.bucket == known.CITED
    rows: list[dict[str, Any]] = []

    def add(name: str, kc: dict[int, boost.Candidates], gc: dict[int, boost.Candidates]) -> None:
        for b in boost.BETAS:
            st = boost.Setting(b)
            k, g = kq.score(kc, st), gq.score(gc, st)
            rows.append(
                {
                    "model": name,
                    "beta": b,
                    "cited": float(k[cited].mean()),
                    "levels": [float(k[kq.bucket == x].mean()) for x in range(known.CITED)],
                    "low": float(k[np.isin(kq.bucket, boost.LOW_LEVELS)].mean()),
                    "graded": float(g.mean()),
                }
            )

    def dumped(ratio: str) -> list[dict[int, boost.Candidates]]:
        return [boost.load(boost.dump_path(out, s, ratio)) for s in ("gen", "judge")]

    add("today", *dumped("1"))
    today = rows[0]
    rows.clear()
    add(CURRENT, *dumped(RATIO))
    ks, dev = d.sets[KNOWN_SETS[known.TUNE]], d.sets["judged-dev"]
    for c in CANDIDATES:
        scores = np.load(model_dir(out, c.name) / "tuning.f8.npy")
        add(
            c.name,
            candidates_of(ks, scores, d.features),
            candidates_of(dev, model_scores(out, c.name, dev), d.features),
        )
    ok = [r for r in rows if r["graded"] >= today["graded"] - boost.DEV_LOSS]
    if not ok:
        raise RuntimeError("no setting keeps the graded quality")
    report = {
        "queries": {n: len(s.sizes) for n, s in d.sets.items()},
        "today": today,
        "chosen": max(ok, key=lambda r: (r["cited"], -r["beta"], r["graded"])),
        "rows": rows,
    }
    (out / "ltr" / "full-tune.json").write_text(json.dumps(report, indent=1) + "\n", "utf-8")
    return report


def gate(out: Path) -> dict[str, Any]:
    """The ship gate, on the setting `tune` chose. Run once."""
    d = Data.load(out)
    pick = json.loads((out / "ltr" / "full-tune.json").read_text("utf-8"))["chosen"]
    if pick["model"] == CURRENT:
        kc = boost.load(boost.dump_path(out, "gen", RATIO))
        gc = boost.load(boost.dump_path(out, "judge", RATIO))
    else:

        def scored(name: str) -> dict[int, boost.Candidates]:
            s = d.sets[name]
            return candidates_of(s, model_scores(out, pick["model"], s), d.features)

        kc, gc = scored(KNOWN_SETS[known.CONFIRM]), scored("judged-test")
    st = boost.Setting(float(pick["beta"]), "cites", RATIO)
    report = {
        "setting": {"model": pick["model"], **dataclasses.asdict(st)},
        **boost.verdict(out, st, kc, gc),
    }
    (out / "ltr" / "full-gate.json").write_text(json.dumps(report, indent=1) + "\n", "utf-8")
    return report
