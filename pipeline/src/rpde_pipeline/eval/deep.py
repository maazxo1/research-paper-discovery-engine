"""Does Deep Search beat the normal search? (ADR-058) And does Ask's checker work? (ADR-059)

The runs come from the web app's own code: `pnpm --filter @rpde/web deep:eval`, `check:eval`.

`rpde full deep questions`      the fixed question sets, drawn once
`rpde full deep judge {set}`    Qwen grades papers in either system's top 50 not graded yet (GPU)
`rpde full deep tune`           scores every setting on the development questions; the choice
`rpde full deep gate`           the ship gate on the held-out questions, once
`rpde full deep litsearch`      LitSearch rows, once
`rpde full deep checker-pairs`  SciFact claims and abstracts for the checker
`rpde full deep checker`        threshold on the tuning pairs; the gate on the test pairs, once
"""

from __future__ import annotations

import json
import logging
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.config import REPO
from rpde_pipeline.eval.metrics import (
    F64,
    bootstrap_ci,
    holm,
    ndcg_at,
    randomization_test,
    recall_at,
)
from rpde_pipeline.eval.rerank import (
    CARD_CHARS,
    cross_scores,
    graded_ndcg,
    per_query,
    read_grades,
    read_lists,
    reranked,
)
from rpde_pipeline.judge.jsonlog import read_log
from rpde_pipeline.judge.run import _rows, _write, judge, judgements_path

log = logging.getLogger("rpde.deep")

SEED = 58
DEV_QUESTIONS = 40
LIT_QUESTIONS = 100
JUDGE = "qwen3:8b"
RELEVANT = 2  # grades that count for recall
DEPTH = 50
NDCG_SLACK, RECALL_SLACK = 0.005, 0.01  # the choice among settings
MAX_LOSS = 0.01  # the ship gate
ALPHA = 0.05
MAX_P95_MS = 60_000
SPLIT = {"dev": "judged-dev", "test": "judged-test"}
RESULTS = REPO / "docs" / "results"

Grades = Mapping[int, Mapping[int, int]]


# ---- question sets ---------------------------------------------------------------------------


def draw(rows: Sequence[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """The same rows every time: a fixed seed over rows in a fixed order."""
    return random.Random(SEED).sample(rows, n)  # noqa: S311 - not for security


def make_questions(out: Path) -> dict[str, int]:
    """Writes the sets that do not exist yet; a drawn set never changes."""

    def rows(path: Path) -> list[dict[str, Any]]:
        return sorted(_rows(path), key=lambda r: r["qid"])

    sets = {
        "dev": draw(rows(out / "ltr/judged-dev.queries.jsonl"), DEV_QUESTIONS),
        "test": rows(out / "ltr/judged-test.queries.jsonl"),
        "litsearch": draw(rows(out / "eval/queries.jsonl"), LIT_QUESTIONS),
    }
    for name, qs in sets.items():
        path = out / "deep" / f"{name}.jsonl"
        wanted = [{"qid": q["qid"], "query": q["query"]} for q in qs]
        if path.exists():
            if list(_rows(path)) != wanted:
                raise SystemExit(f"{path} holds other questions than the fixed draw")
        else:
            _write(path, wanted)
    return {name: len(qs) for name, qs in sets.items()}


# ---- runs and grades -------------------------------------------------------------------------


def read_runs(out: Path, name: str) -> dict[str, dict[int, dict[str, Any]]]:
    """setting → qid → run."""
    runs: dict[str, dict[int, dict[str, Any]]] = {}
    for r in _rows(out / "deep" / f"{name}.runs.jsonl"):
        runs.setdefault(r["setting"], {})[r["qid"]] = r
    return runs


def current_lists(out: Path, name: str) -> dict[int, list[int]]:
    """What visitors get now: the ranker's page in the reranker's order (row G1)."""
    split = SPLIT[name]
    alpha = float(json.loads((out / "rerank/report.json").read_text("utf8"))["alpha"])
    lists = read_lists(out / "rerank" / f"{split}.lists.jsonl")
    ce = per_query(lists, cross_scores(out, split, lists, CARD_CHARS))
    return {q.qid: reranked(q, s, alpha)[:DEPTH] for q, s in zip(lists, ce, strict=True)}


def all_grades(out: Path, name: str) -> dict[int, dict[int, int]]:
    """The earlier grades of the split, and those made for this comparison."""
    grades = {q: dict(g) for q, g in read_grades(out, SPLIT[name])[0].items()}
    for r in read_log(judgements_path(out, JUDGE, "deep")):
        if r["qid"] in grades:
            grades[r["qid"]].setdefault(r["doc"], int(r["O"]))
    return grades


def ungraded(lists: Iterable[Mapping[int, Sequence[int]]], grades: Grades) -> list[dict[str, int]]:
    pairs = {(q, d) for run in lists for q, docs in run.items() for d in docs[:DEPTH]}
    return [{"qid": q, "doc": d} for q, d in sorted(pairs) if d not in grades[q]]


def judge_new(out: Path, name: str) -> int:
    runs = read_runs(out, name)
    asked = {r["qid"] for r in _rows(out / "deep" / f"{name}.jsonl")}
    now = {q: d for q, d in current_lists(out, name).items() if q in asked}
    systems = [now, *({q: r["docs"] for q, r in by_q.items()} for by_q in runs.values())]
    pool = ungraded(systems, all_grades(out, name))
    questions = [*_rows(out / "deep/dev.jsonl"), *_rows(out / "deep/test.jsonl")]
    _write(out / "deep/queries.jsonl", questions)
    _write(out / "deep/pool.jsonl", pool)
    log.info("%s: %d papers to grade", name, len(pool))
    return judge(out, JUDGE, query_set="deep")


@dataclass(frozen=True)
class Scores:
    ndcg10: F64
    recall50: F64

    def means(self) -> dict[str, float]:
        return {"ndcg10": float(self.ndcg10.mean()), "recall50": float(self.recall50.mean())}


def score(run: Mapping[int, Sequence[int]], grades: Grades, qids: Sequence[int]) -> Scores:
    """Every paper in the top 50 must have a grade: an unknown one would count as wrong."""
    missing = ungraded([{q: run[q] for q in qids}], grades)
    if missing:
        raise SystemExit(f"{len(missing)} papers without a grade: run `deep judge` first")
    good = {q: [d for d, g in grades[q].items() if g >= RELEVANT] for q in qids}
    return Scores(
        np.array([graded_ndcg(run[q], grades[q]) for q in qids]),
        recall_at(run, good, qids, DEPTH),
    )


# ---- the choice, and the gate ----------------------------------------------------------------


def choose(table: Mapping[str, Mapping[str, float]]) -> str:
    """The cheapest setting close to the best on both measures; the better nDCG breaks ties."""
    top_n = max(r["ndcg10"] for r in table.values())
    top_r = max(r["recall50"] for r in table.values())
    ok = {
        name: r
        for name, r in table.items()
        if r["ndcg10"] >= top_n - NDCG_SLACK and r["recall50"] >= top_r - RECALL_SLACK
    }
    if not ok:  # no setting is near the best on both: nDCG@10 is the first page, so it decides
        ok = {n: r for n, r in table.items() if r["ndcg10"] >= top_n - NDCG_SLACK}
    return min(ok, key=lambda n: (round(ok[n]["neurons"], 1), -ok[n]["ndcg10"], n))


def tune(out: Path) -> dict[str, Any]:
    qids = [r["qid"] for r in _rows(out / "deep/dev.jsonl")]
    grades = all_grades(out, "dev")
    runs = {s: r for s, r in read_runs(out, "dev").items() if all(q in r for q in qids)}
    if not runs:
        raise SystemExit("no setting has run on every development question yet")
    table: dict[str, dict[str, float]] = {}
    for name, by_q in sorted(runs.items()):
        s = score({q: by_q[q]["docs"] for q in qids}, grades, qids)
        cost = float(np.mean([by_q[q]["neurons"] for q in qids]))
        second = float(np.mean([by_q[q]["round"] == 2 for q in qids]))
        table[name] = {**s.means(), "neurons": cost, "second_round": second}
    now = score(current_lists(out, "dev"), grades, qids)
    report = {
        "questions": len(qids),
        "current": now.means(),
        "settings": table,
        "choice": choose({n: r for n, r in table.items() if not n.startswith("f")}),
    }
    _save("deep-tune", report)
    return report


def verdict(base: Scores, deep: Scores, ms: Sequence[float]) -> dict[str, Any]:
    p = holm(
        [
            randomization_test(base.ndcg10, deep.ndcg10),
            randomization_test(base.recall50, deep.recall50),
        ]
    )
    rows = {}
    for name, b, d, q in (
        ("ndcg10", base.ndcg10, deep.ndcg10, p[0]),
        ("recall50", base.recall50, deep.recall50, p[1]),
    ):
        delta = float((d - b).mean())
        rows[name] = {
            "current": float(b.mean()),
            "deep": float(d.mean()),
            "delta": delta,
            "ci95": bootstrap_ci(d - b),
            "p_holm": q,
            "not_worse": delta >= -MAX_LOSS,
            "better": delta > 0 and q < ALPHA,
        }
    p95 = float(np.percentile(ms, 95))
    passed = (
        all(r["not_worse"] for r in rows.values())
        and any(r["better"] for r in rows.values())
        and p95 <= MAX_P95_MS
    )
    return {"passed": passed, **rows, "p95_ms": p95}


def gate(out: Path) -> dict[str, Any]:
    dest = RESULTS / "deep-gate.json"
    if dest.exists():
        raise SystemExit(f"the gate has run already: {dest}")
    setting = json.loads((RESULTS / "deep-tune.json").read_text("utf8"))["choice"]
    qids = [r["qid"] for r in _rows(out / "deep/test.jsonl")]
    runs = read_runs(out, "test")
    if set(runs) != {setting}:
        raise SystemExit(f"the held-out questions must run with {setting} only, not {set(runs)}")
    by_q = runs[setting]
    grades = all_grades(out, "test")
    base = score(current_lists(out, "test"), grades, qids)
    deep = score({q: by_q[q]["docs"] for q in qids}, grades, qids)
    report = {
        "setting": setting,
        "questions": len(qids),
        **verdict(base, deep, [by_q[q]["ms"] for q in qids]),
        "neurons_mean": float(np.mean([by_q[q]["neurons"] for q in qids])),
    }
    _save("deep-gate", report)
    return report


def litsearch(out: Path) -> dict[str, Any]:
    """Rows on the fixed 100 questions; `E` and `G1` are the full report's own runs."""
    qids = [r["qid"] for r in _rows(out / "deep/litsearch.jsonl")]
    gold = {r["qid"]: r["gold"] for r in _rows(out / "eval/queries.jsonl")}
    systems: dict[str, dict[int, list[int]]] = {}
    for name in ("E", "G1"):
        run: dict[int, list[int]] = {}
        for line in (out / f"eval/runs/{name}.tsv").read_text("utf8").splitlines():
            q, d, *_ = line.split("\t")
            run.setdefault(int(q), []).append(int(d))
        systems[name] = run
    for name, by_q in read_runs(out, "litsearch").items():
        if all(q in by_q for q in qids):
            systems[name] = {q: by_q[q]["docs"] for q in qids}
    base = systems["G1"]
    names = [n for n in systems if n != "G1"]
    ps = holm(
        [
            randomization_test(
                recall_at(base, gold, qids, 20), recall_at(systems[n], gold, qids, 20)
            )
            for n in names
        ]
    )
    report = {
        "questions": len(qids),
        "systems": {
            n: {
                "ndcg10": float(ndcg_at(run, gold, qids, 10).mean()),
                "recall20": float(recall_at(run, gold, qids, 20).mean()),
                "recall50": float(recall_at(run, gold, qids, 50).mean()),
            }
            for n, run in systems.items()
        },
        "recall20_vs_current_p_holm": dict(zip(names, ps, strict=True)),
    }
    _save("deep-litsearch", report)
    return report


# ---- Ask's checker (ADR-059) -----------------------------------------------------------------

TUNE_PAIRS = 300
MIN_PRECISION = 0.90
MIN_LOWER_BOUND = 0.85
MIN_RECALL = 0.5
TUNE_PRECISION = 0.95  # aimed higher than the gate: a threshold loses a little on new data


def checker_pairs(raw: Path, out: Path) -> dict[str, int]:
    """One row per claim and cited abstract; `supported` only for the experts' SUPPORT."""
    corpus = {d["doc_id"]: d for d in _rows(raw / "corpus.jsonl")}
    sizes = {}
    for split, name in (("train", "scifact-tune"), ("dev", "scifact-test")):
        pairs = []
        for c in _rows(raw / f"claims_{split}.jsonl"):
            for d in c["cited_doc_ids"]:
                labels = {e["label"] for e in c["evidence"].get(str(d), [])}
                pairs.append(
                    {
                        "id": f"{c['id']}-{d}",
                        "claim": c["claim"],
                        "title": corpus[d]["title"],
                        "abstract": " ".join(s.strip() for s in corpus[d]["abstract"]),
                        "label": "/".join(sorted(labels)) or "NONE",
                    }
                )
        if split == "train":
            pairs = draw(pairs, TUNE_PAIRS)
        _write(out / "deep" / f"{name}.jsonl", pairs)
        sizes[name] = len(pairs)
    return sizes


def wilson_lower(hits: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = hits / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / (1 + z * z / n)


@dataclass(frozen=True)
class CheckerScore:
    threshold: float
    accepted: int
    precision: float
    precision_lower95: float
    recall: float
    accepted_contradicted: int


def at_threshold(scores: F64, labels: Sequence[str], threshold: float) -> CheckerScore:
    kept = scores >= threshold
    good = np.array([x == "SUPPORT" for x in labels])
    hits, n = int((kept & good).sum()), int(kept.sum())
    against = np.array(["CONTRADICT" in x for x in labels])
    return CheckerScore(
        threshold=threshold,
        accepted=n,
        precision=hits / n if n else 0.0,
        precision_lower95=wilson_lower(hits, n),
        recall=hits / int(good.sum()),
        accepted_contradicted=int((kept & against).sum()),
    )


def pick_threshold(scores: F64, labels: Sequence[str]) -> CheckerScore | None:
    """The threshold that accepts most supported claims at the aimed precision."""
    options = [at_threshold(scores, labels, round(t, 2)) for t in np.arange(0.05, 1.0, 0.01)]
    ok = [o for o in options if o.precision >= TUNE_PRECISION]
    return max(ok, key=lambda o: (o.recall, o.threshold)) if ok else None


def _checker_scores(out: Path, name: str) -> tuple[dict[str, F64], list[str]]:
    pairs = list(_rows(out / "deep" / f"{name}.jsonl"))
    by_form: dict[str, dict[str, float]] = {}
    for r in _rows(out / "deep" / f"{name}.scores.jsonl"):
        by_form.setdefault(r["form"], {})[r["id"]] = r["score"]
    return (
        {
            form: np.array([s[p["id"]] for p in pairs])
            for form, s in by_form.items()
            if all(p["id"] in s for p in pairs)
        },
        [p["label"] for p in pairs],
    )


def checker(out: Path) -> dict[str, Any]:
    """Chooses on the tuning pairs; reads the test pairs only with one form scored on them."""
    scores, labels = _checker_scores(out, "scifact-tune")
    tuned = {f: p for f, s in scores.items() if (p := pick_threshold(s, labels)) is not None}
    if not tuned:
        raise SystemExit("no form reaches the aimed precision on the tuning pairs")
    form = max(tuned, key=lambda f: tuned[f].recall)
    report: dict[str, Any] = {"tuning": {f: asdict(t) for f, t in tuned.items()}, "form": form}
    test, test_labels = _checker_scores(out, "scifact-test")
    if test:
        if set(test) != {form}:
            raise SystemExit(f"the test pairs must be scored with {form} only")
        r = at_threshold(test[form], test_labels, tuned[form].threshold)
        report["test"] = asdict(r) | {
            "pairs": len(test_labels),
            "passed": r.precision >= MIN_PRECISION
            and r.precision_lower95 >= MIN_LOWER_BOUND
            and r.recall >= MIN_RECALL,
        }
    _save("ask-checker", report)
    return report


def _save(name: str, report: Mapping[str, Any]) -> None:
    text = json.dumps(report, indent=1) + "\n"
    (RESULTS / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")
