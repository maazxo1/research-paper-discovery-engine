"""How far the LLM judges agree with human experts (doc 15 §3 step 3, ADR-034).

No in-house human labels exist (the project owner does no manual labelling), so the judges
grade pairs from two public collections whose grades come from experts, and their grades are
compared with the experts':

* **CSFCube** (Mysore et al., NeurIPS 2021; CC BY-NC 4.0): computer-science papers graded
  0–3 for one facet (background, method, result) of a query paper, by graduate-level
  annotators. Both annotators' grades are kept, so judge-vs-expert agreement can be set
  against expert-vs-expert agreement on the same pairs.
* **TREC-COVID** (NIST assessors, via BEIR): natural-language questions, articles graded
  0 (not), 1 (partially) or 2 (relevant). A judge's 0–3 grade is mapped onto 0–2 by joining
  its 2 and 3.

Each collection is sampled with the same number of pairs per expert grade (all pairs where
a grade is rarer), so agreement is not dominated by the many non-relevant pairs; κ on such a
sample is higher than at natural prevalence, which the report states. The judges' grades are
logged per collection and model (resumable), and `report` chooses how training labels
combine the two judges: the rule with the best mean quadratic κ over both collections.
"""

from __future__ import annotations

import ast
import csv
import json
import logging
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from rpde_pipeline.judge import umbrela
from rpde_pipeline.judge.agreement import cohen_kappa, confusion
from rpde_pipeline.judge.jsonlog import SYNC_EVERY, open_for_append, read_log, sync
from rpde_pipeline.judge.ollama import JUDGES, Ollama

log = logging.getLogger(__name__)

PER_GRADE = 150
SEED = 20261224
#: CSFCube facet → the sentence labels its query text is made of.
FACET_LABELS = {
    "background": ("background_label", "objective_label"),
    "method": ("method_label",),
    "result": ("result_label",),
}


@dataclass(frozen=True, slots=True)
class Pair:
    collection: str
    qid: str
    doc: str
    query: str
    title: str
    abstract: str
    #: The adjudicated expert grade, on the collection's own scale.
    human: int
    #: The two experts' separate grades, where the collection has them (CSFCube).
    ann1: int | None = None
    ann2: int | None = None


#: Highest grade of each collection's scale (0..max).
SCALE = {"csfcube": 3, "trec-covid": 2}


def to_scale(judge_grade: int, collection: str) -> int:
    """A 0–3 judge grade on the collection's scale (TREC-COVID: 2 and 3 are both 'relevant')."""
    return min(judge_grade, SCALE[collection])


def _sentences(raw: object) -> list[str]:
    if isinstance(raw, list):
        return [str(s) for s in raw]
    return [str(s) for s in ast.literal_eval(str(raw))]


def _grade(x: Any) -> int | None:
    """An annotator's grade, or None where CSFCube marks it ungraded (-1)."""
    g = int(x)
    return g if g >= 0 else None


def csfcube_pairs(root: Path) -> list[Pair]:
    papers: dict[str, dict[str, Any]] = {}
    with (root / "abstracts-csfcube-preds.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                papers[str(r["paper_id"])] = r
    out: list[Pair] = []
    for facet, labels in FACET_LABELS.items():
        anns = json.loads((root / f"test-pid2anns-csfcube-{facet}.json").read_text("utf-8"))
        for qpid, a in anns.items():
            qp = papers[str(qpid)]
            sents = _sentences(qp["abstract"])
            tags = _sentences(qp["pred_labels"])
            part = " ".join(s for s, t in zip(sents, tags, strict=False) if t in labels)
            query = (
                f"Papers whose {facet} is similar to this paper's {facet}: "
                f"{qp['title']}. {part or ' '.join(sents)}"
            )
            # Each query was graded by two of the four annotators (ann1..ann4).
            first, second = sorted(k for k in a if k.startswith("relevance_ann"))
            for i, cand in enumerate(a["cands"]):
                p = papers.get(str(cand))
                if p is None:
                    continue
                out.append(
                    Pair(
                        "csfcube",
                        f"{qpid}:{facet}",
                        str(cand),
                        query,
                        str(p["title"]),
                        " ".join(_sentences(p["abstract"])),
                        int(a["relevance_adju"][i]),
                        _grade(a[first][i]),
                        _grade(a[second][i]),
                    )
                )
    return out


def trec_covid_pairs(root: Path) -> list[Pair]:
    queries = {
        str(r["_id"]): str(r["text"]) for r in pq.read_table(root / "queries.parquet").to_pylist()
    }
    qrels: list[tuple[str, str, int]] = []
    with (root / "test.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            g = int(row["score"])
            if g >= 0:  # -1 marks a document that was not judged properly
                qrels.append((row["query-id"], row["corpus-id"], g))
    wanted = {d for _q, d, _g in qrels}
    docs: dict[str, tuple[str, str]] = {}
    t = pq.read_table(root / "corpus.parquet", columns=["_id", "title", "text"])
    for i, t_, x in zip(
        t.column("_id").to_pylist(),
        t.column("title").to_pylist(),
        t.column("text").to_pylist(),
        strict=True,
    ):
        # Title-only records are left out: every paper in our corpus has an abstract, and
        # NIST's assessors read more than a title, so grading a bare title is a different task.
        if i in wanted and (x or "").strip():
            docs[i] = (t_ or "", x)
    return [
        Pair("trec-covid", q, d, queries[q], *docs[d], g)
        for q, d, g in qrels
        if d in docs and q in queries
    ]


def stratified(pairs: Sequence[Pair], per_grade: int = PER_GRADE, seed: int = SEED) -> list[Pair]:
    """Up to `per_grade` pairs of each expert grade, drawn reproducibly."""
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    by: dict[int, list[Pair]] = defaultdict(list)
    for p in pairs:
        by[p.human].append(p)
    out: list[Pair] = []
    for g in sorted(by):
        group = sorted(by[g], key=lambda p: (p.qid, p.doc))
        out += rng.sample(group, min(per_grade, len(group)))
    return out


def sample_path(out: Path, collection: str) -> Path:
    return out / "calibration" / f"{collection}.sample.jsonl"


def grades_path(out: Path, collection: str, model: str) -> Path:
    return out / "calibration" / f"{collection}.{model.replace(':', '_')}.jsonl"


def write_sample(pairs: Iterable[Pair], dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with dest.open("w", encoding="utf-8", newline="\n") as f:
        for p in pairs:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_sample(path: Path) -> list[Pair]:
    with path.open(encoding="utf-8") as f:
        return [Pair(**json.loads(line)) for line in f if line.strip()]


def judge_sample(
    pairs: Sequence[Pair], dest: Path, client: Callable[[str], umbrela.Judgement]
) -> int:
    """Grades every pair not yet in `dest`; appends as it goes (resumable)."""
    done = {(r["qid"], r["doc"]) for r in read_log(dest)}
    todo = [p for p in pairs if (p.qid, p.doc) not in done]
    with open_for_append(dest) as f:
        for i, p in enumerate(todo):
            g = client(umbrela.prompt(p.query, p.title, p.abstract))
            f.write(json.dumps({"qid": p.qid, "doc": p.doc, "O": g.o}) + "\n")
            if (i + 1) % SYNC_EVERY == 0:
                sync(f)
                log.info("%s: %d / %d graded", dest.name, i + 1, len(todo))
    return len(todo)


#: Ways to turn the two judges' grades into one training label.
COMBINE: dict[str, Callable[[int, int], int]] = {
    "qwen3:8b": lambda a, _b: a,
    "llama3.1:8b": lambda _a, b: b,
    "mean (rounded half up)": lambda a, b: (a + b + 1) // 2,
    "min": min,
}


def agreement(human: Sequence[int], judged: Sequence[int], k: int) -> dict[str, float]:
    n = len(human)
    return {
        "pairs": float(n),
        "kappa": cohen_kappa(human, judged, "none", k),
        "kappa_quadratic": cohen_kappa(human, judged, "quadratic", k),
        "exact": sum(h == j for h, j in zip(human, judged, strict=True)) / n,
        "inflation": sum(j > h for h, j in zip(human, judged, strict=True)) / n,
        "deflation": sum(j < h for h, j in zip(human, judged, strict=True)) / n,
    }


def report(out: Path, models: Sequence[str] = tuple(JUDGES)) -> dict[str, Any]:
    if tuple(models) != ("qwen3:8b", "llama3.1:8b"):
        raise ValueError("COMBINE assumes the judges (qwen3:8b, llama3.1:8b) in that order")
    rep: dict[str, Any] = {"collections": {}}
    mean_qk: dict[str, list[float]] = defaultdict(list)
    for coll, top in SCALE.items():
        pairs = read_sample(sample_path(out, coll))
        grades = [
            {(r["qid"], r["doc"]): int(r["O"]) for r in read_log(grades_path(out, coll, m))}
            for m in models
        ]
        both = [p for p in pairs if all((p.qid, p.doc) in g for g in grades)]
        if not both:
            raise RuntimeError(f"{coll}: no pair graded by every judge yet")
        human = [p.human for p in both]
        k = top + 1
        c: dict[str, Any] = {"graded": len(both), "sampled": len(pairs), "rules": {}}
        for name, rule in COMBINE.items():
            judged = [
                to_scale(rule(grades[0][(p.qid, p.doc)], grades[1][(p.qid, p.doc)]), coll)
                for p in both
            ]
            a = agreement(human, judged, k)
            c["rules"][name] = {**a, "confusion": confusion(human, judged, k).tolist()}
            mean_qk[name].append(a["kappa_quadratic"])
        # Expert-vs-expert ceiling: only pairs both annotators graded (CSFCube
        # marks an ungraded candidate with -1).
        twice = [
            (p.ann1, p.ann2)
            for p in both
            if p.ann1 is not None and p.ann2 is not None and 0 <= p.ann1 < k and 0 <= p.ann2 < k
        ]
        if twice:
            c["expert_vs_expert"] = {
                **agreement([x for x, _ in twice], [y for _, y in twice], k),
                "pairs": len(twice),
            }
        rep["collections"][coll] = c
    best = max(mean_qk, key=lambda n: sum(mean_qk[n]) / len(mean_qk[n]))
    rep["chosen_rule"] = best
    rep["mean_kappa_quadratic"] = {n: sum(v) / len(v) for n, v in mean_qk.items()}
    dest = out / "calibration" / "report.json"
    dest.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    return rep


def prepare(out: Path, raw: Path) -> dict[str, int]:
    """Writes the stratified samples of both collections."""
    counts = {}
    for coll, load in (("csfcube", csfcube_pairs), ("trec-covid", trec_covid_pairs)):
        pairs = load(raw / coll)
        counts[coll] = write_sample(stratified(pairs), sample_path(out, coll))
        log.info("%s: %d pairs, sampled %d", coll, len(pairs), counts[coll])
    return counts


def run(out: Path, model: str) -> int:
    client = Ollama(model)
    try:
        return sum(
            judge_sample(
                read_sample(sample_path(out, coll)), grades_path(out, coll, model), client.judge
            )
            for coll in SCALE
        )
    finally:
        client.close()
