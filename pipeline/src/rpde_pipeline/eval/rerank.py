"""Does the cross-encoder pass help, and with which blend weight? (ADR-039, rows G, G1, H)

`rpde <profile> rerank tune`       judged-dev picks α, judged-test is the ship gate
`rpde <profile> rerank litsearch`  rows G, G1 and H for the LitSearch report, run once after

The lists come from `tools/eval-runner` (`rerank.ts`): the served first page with the ranker
scores the Worker signs into the rerank token. The cross-encoder runs on the local GPU, which
scores like Workers AI (docs/results/rerank-parity.md). The blend here is the Worker's
`blendOrder` (packages/ranking/src/blend.ts); a shared fixture keeps the two equal.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.config import REPO
from rpde_pipeline.eval.metrics import F64
from rpde_pipeline.eval.rerank_parity import MODEL, clip
from rpde_pipeline.judge.run import texts
from rpde_pipeline.ltr import popularity
from rpde_pipeline.ltr.judged import ship_gate
from rpde_pipeline.ltr.train import _idcg as ideal_dcg
from rpde_pipeline.ltr.train import dcg_gain

log = logging.getLogger("rpde.rerank")

ALPHAS = tuple(round(0.1 * i, 1) for i in range(11))
K = 10
TITLE_CHARS = 300  # MAX_TITLE in the web app
CARD_CHARS = 300  # SNIPPET_CHARS in the index builder
LONG_CHARS = 1_200  # row G
MIN_SPREAD = 1e-9  # as blend.ts


@dataclass(frozen=True)
class RankedList:
    qid: int
    query: str
    docs: list[int]
    ltr: F64  # scores of the first len(ltr) docs: the page that is reranked
    qpp: str


def cut_at_word(text: str, limit: int) -> str:
    """As `cutAtWord` in the index builder: the snippet stored in a result card."""
    t = text.strip()
    if len(t) <= limit:
        return t
    head = t[:limit]
    space = head.rfind(" ")
    cut = head[:space] if space > limit * 0.6 else head
    return re.sub(r"[\s,;:.–—-]+$", "", cut) + "…"


def text_of(title: str, abstract: str, chars: int) -> str:
    snippet = cut_at_word(abstract, chars)
    t = clip(title, TITLE_CHARS)
    return f"{t}. {snippet}" if snippet else t


def z_scores(x: F64) -> F64:
    sd = float(np.sqrt(np.mean((x - x.mean()) ** 2))) if len(x) else 0.0
    return (x - x.mean()) / sd if sd >= MIN_SPREAD else np.zeros(len(x))


def blend_order(ce: F64, ltr: F64, alpha: float) -> list[int]:
    """Indices best first; ties keep the input (ranker) order. = `blendOrder`."""
    s = alpha * z_scores(ce) + (1 - alpha) * z_scores(ltr)
    return [int(i) for i in np.argsort(-s, kind="stable")]


def reranked(q: RankedList, ce: F64, alpha: float) -> list[int]:
    n = len(q.ltr)
    return [q.docs[i] for i in blend_order(ce, q.ltr, alpha)] + q.docs[n:]


def graded_ndcg(docs: Sequence[int], grades: Mapping[int, int], k: int = K) -> float:
    """nDCG@k with 2^g - 1 gains, as the ranker's training and ship gate."""
    ideal = ideal_dcg(list(grades.values()), k)
    if ideal <= 0:
        return 0.0
    gains = dcg_gain(np.array([grades.get(d, 0) for d in docs[:k]], dtype=np.float64))
    return float(gains @ (1.0 / np.log2(np.arange(2, len(gains) + 2)))) / ideal


# ---- inputs --------------------------------------------------------------------------------


def make_lists(out: Path, site: Path, name: str) -> Path:
    pnpm = shutil.which("pnpm")
    if pnpm is None:
        raise SystemExit("pnpm is not on PATH (needed for tools/eval-runner)")
    args = ["--in", str(out.resolve()), "--site", str(site.resolve()), "--set", name]
    cmd = [pnpm, "--filter", "@rpde/eval-runner", "rerank", *args]
    subprocess.run(cmd, cwd=REPO, check=True)  # noqa: S603 - fixed argv, no shell
    return out / "rerank" / f"{name}.lists.jsonl"


def read_lists(path: Path) -> list[RankedList]:
    rows = [json.loads(line) for line in path.read_text("utf8").splitlines() if line.strip()]
    return [
        RankedList(r["qid"], r["query"], r["docs"], np.array(r["ltr"], np.float64), r["qpp"])
        for r in rows
    ]


def cross_scores(out: Path, name: str, lists: Sequence[RankedList], chars: int) -> F64:
    """One score per reranked paper, in list order, cached by the exact input texts."""
    wanted = {d for q in lists for d in q.docs[: len(q.ltr)]}
    t = texts(out / "docs.parquet", wanted)
    pairs = [(q.query, text_of(*t[d], chars)) for q in lists for d in q.docs[: len(q.ltr)]]
    digest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode()).hexdigest()[:16]
    cache = out / "rerank" / f"{name}.{chars}.{digest}.npy"
    if cache.exists():
        return np.asarray(np.load(cache), dtype=np.float64)
    import torch
    from sentence_transformers import CrossEncoder

    half = {"torch_dtype": torch.float16} if torch.cuda.is_available() else {}
    ce = CrossEncoder(MODEL, max_length=512, model_kwargs=half)
    s = np.asarray(ce.predict(pairs, batch_size=32, show_progress_bar=False), dtype=np.float64)
    if len(s) != len(pairs) or not np.isfinite(s).all():
        raise RuntimeError("missing or non-finite cross-encoder scores")
    np.save(cache, s)
    log.info("%s: %d pairs scored (%d chars)", name, len(pairs), chars)
    return s


def per_query(lists: Sequence[RankedList], flat: F64) -> list[F64]:
    ends = np.cumsum([len(q.ltr) for q in lists])
    if ends[-1] != len(flat):
        raise ValueError("one cross-encoder score per reranked paper")
    return np.split(flat, ends[:-1])


def read_grades(out: Path, split: str) -> tuple[dict[int, dict[int, int]], dict[int, int]]:
    """(grades, popularity stratum) by qid."""
    path = out / "ltr" / f"{split}.queries.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf8").splitlines() if line.strip()]
    return (
        {r["qid"]: {int(d): int(g) for d, g in r["grades"].items()} for r in rows},
        {r["qid"]: int(r["bucket"]) for r in rows},
    )


# ---- tune on judged-dev, gate on judged-test -----------------------------------------------


def choose(dev: Mapping[float, float]) -> float:
    """The α with the best dev score; ties go to the smaller one (less reranking)."""
    return min(dev, key=lambda a: (-dev[a], a))


def tune(out: Path, site: Path) -> dict[str, Any]:
    data = {}
    for split in ("judged-dev", "judged-test"):
        lists = read_lists(make_lists(out, site, split))
        grades, bucket = read_grades(out, split)
        ce = per_query(lists, cross_scores(out, split, lists, CARD_CHARS))
        data[split] = (lists, ce, grades, np.array([bucket[q.qid] for q in lists]))

    def ndcg(split: str, alpha: float, adaptive: bool = False) -> F64:
        lists, ce, grades, _ = data[split]
        used = [0.0 if adaptive and q.qpp != "rerank" else alpha for q in lists]
        return np.array(
            [
                graded_ndcg(reranked(q, s, a), grades[q.qid])
                for q, s, a in zip(lists, ce, used, strict=True)
            ]
        )

    strata = data["judged-dev"][3]
    dev = {a: popularity.stratified_mean(ndcg("judged-dev", a), strata) for a in ALPHAS}
    alpha = choose(dev)
    lists, _, grades, strata = data["judged-test"]
    base, always = ndcg("judged-test", 0.0), ndcg("judged-test", alpha)
    adaptive = ndcg("judged-test", alpha, adaptive=True)
    gain = float(always.mean() - base.mean())
    report = {
        "model": MODEL,
        "alpha": alpha,
        "queries": {s: len(d[0]) for s, d in data.items()},
        "dev_stratified_ndcg10": {str(a): v for a, v in dev.items()},
        # `rrf` is the base order here: the learned ranker's page without reranking.
        "gate": asdict(ship_gate(base, always, strata)),
        "adaptive": {
            "ndcg10": float(adaptive.mean()),
            "share_reranked": float(np.mean([q.qpp == "rerank" for q in lists])),
            "share_of_gain_kept": float(adaptive.mean() - base.mean()) / gain if gain else None,
        },
        "judged_share_top10": float(
            np.mean([d in grades[q.qid] for q in lists for d in q.docs[:K]])
        ),
        # Reported only; the choice never looks at it.
        "test_ndcg10_by_alpha": {str(a): float(ndcg("judged-test", a).mean()) for a in ALPHAS},
    }
    dest = out / "rerank" / "report.json"
    dest.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    return report


# ---- LitSearch rows ------------------------------------------------------------------------


def litsearch_rows(out: Path, site: Path) -> dict[str, int]:
    """Writes eval/runs/{G,G1,H}.tsv with the α `tune` chose."""
    alpha = float(json.loads((out / "rerank" / "report.json").read_text("utf8"))["alpha"])
    lists = read_lists(make_lists(out, site, "litsearch"))
    card = per_query(lists, cross_scores(out, "litsearch", lists, CARD_CHARS))
    long = per_query(lists, cross_scores(out, "litsearch", lists, LONG_CHARS))
    rows = {
        "G": [reranked(q, s, alpha) for q, s in zip(lists, long, strict=True)],
        "G1": [reranked(q, s, alpha) for q, s in zip(lists, card, strict=True)],
        "H": [
            reranked(q, s, alpha if q.qpp == "rerank" else 0.0)
            for q, s in zip(lists, card, strict=True)
        ],
    }
    for name, run in rows.items():
        lines = [
            f"{q.qid}\t{d}\t{r + 1}\t{len(docs) - r}"
            for q, docs in zip(lists, run, strict=True)
            for r, d in enumerate(docs)
        ]
        (out / "eval" / "runs" / f"{name}.tsv").write_text("\n".join(lines) + "\n", "utf8")
    return {"queries": len(lists), "reranked_by_H": sum(q.qpp == "rerank" for q in lists)}
