"""LitSearch ablation (doc 08 §4) on a built index: `rpde eval litsearch [--profile full]`.

The chain:

1. `tools/eval-runner prepare`  parse every query with the production parser
2. `embed_queries`              the production embedder (with its query prompt), local GPU
3. `exact_dense`                row B: exact cosine over all corpus vectors
4. `tools/eval-runner run`      rows A–A3, B1, C0, C, E, F and T0–T3
5. `report`                     metrics, CIs, paired randomisation tests, Holm → docs/results

The full corpus runs the production rows only: the references A, A1, A2 and T0–T3 hold every
posting in memory and study choices already made on the sample.

LitSearch is test-only (doc 08 §2): nothing here tunes anything.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from rpde_pipeline.config import FULL, REPO, SAMPLE
from rpde_pipeline.embed import EMBEDDER, check_tag, matrix_tag, write_tag
from rpde_pipeline.eval.metrics import (
    F64,
    Comparison,
    Qrels,
    Run,
    bootstrap_ci,
    holm,
    ndcg_at,
    randomization_test,
    recall_at,
)

log = logging.getLogger("rpde.eval")

#: Short model name for report labels, e.g. "Qwen3-Embedding-0.6B".
EMBEDDER_LABEL = EMBEDDER.hf_name.rsplit("/", 1)[-1]

EVAL = SAMPLE / "eval"
RESULTS = REPO / "docs" / "results"
TOP = 100

ROWS: dict[str, str] = {
    "A": "BM25F exact (float impacts, no pruning)",
    "A1": "BM25F u8 impacts",
    "A2": "A1 + static pruning (df > 20k → top 20k)",
    "A3": "A2 + score-at-a-time early termination, 8 KB heads + ≤ 2 tails (production lexical)",
    "B": f"Dense exact ({EMBEDDER_LABEL}, float cosine over every paper)",
    "B1": "Dense IVF, 8–12 probes + 1-bit asymmetric scoring (production dense, ADR-027)",
    "C0": "RRF(A3, B1), weights by query class (production quick mode, ADR-029)",
    "C": "C0 + cluster diversification of the first 20 (removed by ADR-029)",
    "E": "C0 reordered by the learned ranker (LambdaMART on judged generated queries, "
    "text features only: row D of doc 08)",
    "E0": "C0 reordered by the CitCtx-trained ranker, unweighted (superseded, ADR-034)",
    "E2": "C0 reordered by the CitCtx-trained ranker, popularity-balanced, no citation graph"
    " (superseded, ADR-034)",
    "F": "E's first 20, then up to 40 papers that two or more of them cite or are cited by, then"
    " the rest (citation expansion, Deep Search only)",
    "G": "E + cross-encoder on every query, title + 1,200 characters (reference; ADR-039)",
    "G1": "E + cross-encoder on every query, title + card snippet (production; ADR-039)",
    "H": "E + cross-encoder with skip rule v1, card snippet (rejected: it never skips; ADR-039)",
}
TOKENIZER_ROWS: dict[str, str] = {
    "T0": "Porter2 (Snowball) + bigrams (production analyzer)",
    "T1": "Porter2, no bigrams",
    "T2": "S-stemmer (Harman 1991), no bigrams",
    "T3": "no stemming, no bigrams",
}
# Adjacent rows: each pair isolates one engineering step (doc 08 §4).
COMPARISONS: list[tuple[str, str]] = [
    ("A", "A1"),
    ("A1", "A2"),
    ("A2", "A3"),
    ("B", "B1"),
    ("A3", "C0"),
    ("B1", "C0"),
    ("C0", "C"),
    ("C0", "E"),
    ("C0", "E0"),
    ("C0", "E2"),
    ("E", "G"),
    ("E", "G1"),
    ("E", "H"),
    ("T1", "T0"),
    ("T1", "T2"),
    ("T1", "T3"),
]
Metric = Callable[[Run, Qrels, Sequence[int]], F64]
METRICS: dict[str, Metric] = {
    "R@5": lambda run, qrels, q: recall_at(run, qrels, q, 5),
    "R@20": lambda run, qrels, q: recall_at(run, qrels, q, 20),
    "nDCG@10": lambda run, qrels, q: ndcg_at(run, qrels, q, 10),
    "R@100": lambda run, qrels, q: recall_at(run, qrels, q, 100),
}
PRIMARY = ("R@20", "nDCG@10")
# Row F leaves the first 20 unchanged by design, so it is tested on recall below them.
DEEP_COMPARISONS: list[tuple[str, str]] = [("E", "F")]
DEEP_METRIC = "R@100"


# ---- 1 + 4: the TypeScript runner -----------------------------------------------------------


def _runner(out: Path, *args: str) -> None:
    pnpm = shutil.which("pnpm")
    if pnpm is None:
        raise SystemExit("pnpm is not on PATH (needed for tools/eval-runner)")
    cmd = [pnpm, "--filter", "@rpde/eval-runner", "eval", *args, "--in", str(out.resolve())]
    log.info("running %s", " ".join(cmd[1:]))
    subprocess.run(cmd, cwd=REPO, check=True)  # noqa: S603 - fixed argv, no shell


# ---- 2 + 3: query embeddings and exact dense ------------------------------------------------


def read_queries(path: Path = EVAL / "queries.jsonl") -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf8").splitlines() if line.strip()]


def query_tag() -> dict[str, Any]:
    return matrix_tag(EMBEDDER.hf_name, EMBEDDER.dim, EMBEDDER.query_prompt)


def embed_queries(queries: Sequence[dict[str, Any]], out: Path) -> np.ndarray:
    """The production embedder on the parser's dense text, with its query prompt: what the
    Worker sends to Workers AI as `queries` (spike 05b: cosine >= 0.9995 between the two)."""
    from rpde_pipeline.embed import BATCH, load_model

    texts = [q["dense_text"] or q["query"] for q in queries]
    model = load_model(EMBEDDER.hf_name)
    kw: dict[str, Any] = {"prompt_name": EMBEDDER.query_prompt} if EMBEDDER.query_prompt else {}
    vecs: np.ndarray = np.asarray(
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
    log.info("embedded %d queries → %s", len(texts), out)
    return vecs


def doc_order(out: Path = SAMPLE) -> np.ndarray:
    """Corpus row of each doc id. Doc ids are cluster-major (export.py); papers are matched
    on their identifiers, and the mapping must be a bijection."""
    from rpde_pipeline.corpus import read_columns

    key = ["source", "openalex_id", "s2_corpus_id"]

    def keys(t: Any) -> Any:
        return zip(*(t.column(c).to_pylist() for c in key), strict=True)

    corpus = read_columns(out / "corpus.parquet", key)
    row_of = {k: i for i, k in enumerate(keys(corpus))}
    if len(row_of) != corpus.num_rows:
        raise RuntimeError("corpus identifiers are not unique")
    docs = pq.read_table(out / "docs.parquet", columns=["doc_id", *key])
    order = np.full(docs.num_rows, -1, dtype=np.int64)
    ids = docs.column("doc_id").to_numpy()
    order[ids] = [row_of[k] for k in keys(docs)]
    if docs.num_rows != corpus.num_rows or len(np.unique(order)) != len(order) or order.min() < 0:
        raise RuntimeError("docs.parquet does not map one-to-one onto the corpus")
    return order


def exact_dense(
    qvecs: np.ndarray,
    qids: Sequence[int],
    out: Path,
    k: int = TOP,
    corpus: Path = SAMPLE,
    vectors: Path | None = None,
) -> None:
    """Row B: exact cosine top k over every paper of the corpus directory. The matrix (one row
    per corpus row) stays on disk and is scored in blocks."""
    from rpde_pipeline.vectors import nearest

    x = np.load(vectors or corpus / "vectors.f16.npy", mmap_mode="r")
    order = doc_order(corpus)
    doc_of_row = np.empty(len(order), dtype=np.int64)
    doc_of_row[order] = np.arange(len(order))
    rows, scores = nearest(x, qvecs, k)
    lines = []
    for q, near, s in zip(qids, rows, scores, strict=True):
        docs = doc_of_row[near]
        best = np.lexsort((docs, -s))  # best first, ties by doc id
        lines += [f"{q}\t{docs[j]}\t{r + 1}\t{s[j]:.9g}" for r, j in enumerate(best)]
    out.write_text("\n".join(lines) + "\n", "utf8")


# ---- 5: report ------------------------------------------------------------------------------


def read_run(path: Path) -> dict[int, list[int]]:
    run: dict[int, list[int]] = {}
    for line in path.read_text("utf8").splitlines():
        if line:
            q, d, _rank, _score = line.split("\t")
            run.setdefault(int(q), []).append(int(d))
    return run


@dataclass(frozen=True)
class RowResult:
    name: str
    label: str
    means: dict[str, float]
    ci: dict[str, tuple[float, float]]
    per_query: dict[str, np.ndarray]


def evaluate(
    runs: Mapping[str, Run], labels: dict[str, str], qrels: Qrels, qids: Sequence[int]
) -> dict[str, RowResult]:
    out = {}
    for name, run in runs.items():
        pq_ = {m: f(run, qrels, qids) for m, f in METRICS.items()}
        out[name] = RowResult(
            name=name,
            label=labels[name],
            means={m: float(v.mean()) for m, v in pq_.items()},
            ci={m: bootstrap_ci(v) for m, v in pq_.items()},
            per_query=pq_,
        )
    return out


def compare(rows: dict[str, RowResult], pairs: Sequence[tuple[str, str]]) -> list[Comparison]:
    raw: list[tuple[str, str, str, float, float]] = []
    tests = [(m, a, b) for m in PRIMARY for a, b in pairs]
    tests += [(DEEP_METRIC, a, b) for a, b in DEEP_COMPARISONS]
    for metric, a, b in tests:
        if a in rows and b in rows:
            pa, pb = rows[a].per_query[metric], rows[b].per_query[metric]
            raw.append((a, b, metric, float((pb - pa).mean()), randomization_test(pa, pb)))
    adjusted = holm([r[4] for r in raw])
    return [
        Comparison(base=a, system=b, metric=m, delta=d, p=p, p_holm=ph)
        for (a, b, m, d, p), ph in zip(raw, adjusted, strict=True)
    ]


# Published LitSearch Table 3 (Ajith et al., EMNLP 2024; arXiv 2407.18940v2), title +
# abstract retrieval over their 64,183-paper corpus. Columns as in PAPER_SLICES.
PUBLISHED: dict[str, tuple[float, ...]] = {
    "BM25 (published)": (37.4, 38.5, 48.6, 62.6, 39.9, 50.0),
    "E5-large-v2 (published)": (55.8, 50.4, 54.3, 62.6, 55.4, 56.2),
    "GritLM-7B (published)": (69.7, 67.7, 74.3, 82.5, 70.8, 74.8),
}
# (column, query-set prefix or None for all, specificity, k); specificity 0 = broad, 1 = specific.
PAPER_SLICES: list[tuple[str, str | None, int, int]] = [
    ("Inline broad R@20", "inline", 0, 20),
    ("Inline specific R@5", "inline", 1, 5),
    ("Author broad R@20", "manual", 0, 20),
    ("Author specific R@5", "manual", 1, 5),
    ("All broad R@20", None, 0, 20),
    ("All specific R@5", None, 1, 5),
]


def paper_slices(
    runs: Mapping[str, Run], qrels: Qrels, queries: Sequence[dict[str, Any]], names: Sequence[str]
) -> dict[str, tuple[float, ...]]:
    """LitSearch's own reporting convention (Table 3), in percent, for a sanity check."""
    out: dict[str, tuple[float, ...]] = {}
    for name in names:
        if name not in runs:
            continue
        cells = []
        for _col, prefix, spec, k in PAPER_SLICES:
            qids = [
                q["qid"]
                for q in queries
                if q["specificity"] == spec
                and (prefix is None or str(q["query_set"]).startswith(prefix))
            ]
            cells.append(
                100 * float(recall_at(runs[name], qrels, qids, k).mean()) if qids else math.nan
            )
        out[name] = tuple(cells)
    return out


def _git_sha() -> str:
    git = shutil.which("git")
    if git is None:
        return "unknown"
    r = subprocess.run(  # noqa: S603 - fixed argv
        [git, "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
    )
    return r.stdout.strip() or "unknown"


def _fmt_row(r: RowResult) -> str:
    cells = [f"{r.means[m]:.3f}" for m in METRICS]
    lo, hi = r.ci["R@20"]
    return f"| {r.name} | {r.label} | " + " | ".join(cells) + f" | {lo:.3f}–{hi:.3f} |"


BASELINE = RESULTS / "litsearch-sample-baseline.json"


def _baseline_section(rows: dict[str, RowResult]) -> list[str]:
    """The first, fully held-out run (commit 727b111), beside the current one (ADR-029)."""
    if not BASELINE.exists():
        return []
    base = json.loads(BASELINE.read_text("utf8"))
    out = [
        "### Held-out baseline (before ADR-029)",
        "",
        f"The first run (commit `{base['git_sha']}`, bge-m3) was fully held out. ADR-029 then "
        "changed the parser's term selection and removed diversification because of it, so "
        "the rows above are no longer strictly held out. ADR-030 also replaced the embedder "
        "(bge-m3 → Qwen3-Embedding-0.6B, chosen on the same queries by the bake-off), which "
        "moves rows B–C. Both are shown.",
        "",
        "| Row | R@20 held out | R@20 now | nDCG@10 held out | nDCG@10 now |",
        "|---|---|---|---|---|",
    ]
    for name in ROWS:
        if name in rows and name in base["rows"]:
            b = base["rows"][name]["means"]
            n = rows[name].means
            out.append(
                f"| {name} | {b['R@20']:.3f} | {n['R@20']:.3f} | "
                f"{b['nDCG@10']:.3f} | {n['nDCG@10']:.3f} |"
            )
    return [*out, ""]


def _stars(p: float) -> str:
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def _tokenizer_section(rows: dict[str, RowResult], head: str, sep: str) -> list[str]:
    if not any(k in rows for k in TOKENIZER_ROWS):
        return []
    return [
        "## Tokenizer ablation",
        "",
        "Exact float BM25F, every distinct query term (no 12-term cap), title and abstract "
        "fields as in production. Only the analyzer changes, on both the documents and the "
        "queries.",
        "",
        head,
        sep,
        *(_fmt_row(rows[k]) for k in TOKENIZER_ROWS if k in rows),
        "",
    ]


def _expansion_section(runs_meta: dict[str, Any]) -> list[str]:
    x = runs_meta.get("expansion")
    if not x:
        return []
    return [
        "### Citation expansion (row F)",
        "",
        f"Expansion adds {x['added']['p50']} papers to the median query (max "
        f"{x['added']['max']}). Of the {x['gold_missed']} gold papers that row E does not have "
        f"in its first {x['seeds']}, expansion reaches {x['gold_reached']}; "
        f"{x['gold_reached_new']} of those are nowhere in row E's candidates.",
        "",
    ]


def write_report(
    rows: dict[str, RowResult],
    comparisons: list[Comparison],
    queries: Sequence[dict[str, Any]],
    runs_meta: dict[str, Any],
    slices: dict[str, tuple[float, ...]] | None = None,
    out_dir: Path = RESULTS,
    profile: str = "sample",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_q = len(queries)
    n_gold = sum(len(q["gold"]) for q in queries)
    head = "| Row | System | " + " | ".join(METRICS) + " | R@20 95% CI |"
    sep = "|---|---|" + "---|" * (len(METRICS) + 1)
    prod = runs_meta["production"]
    lines = [
        f"# LitSearch ablation: {profile} index",
        "",
        f"Generated by `uv run rpde eval litsearch` on {datetime.now(UTC):%Y-%m-%d} at commit "
        f"`{_git_sha()}`. Index v{runs_meta['index_version']}: "
        f"{runs_meta['n_docs']:,} papers (the LitSearch corpus plus OpenAlex CS papers). "
        f"{n_q} LitSearch queries, {n_gold} gold papers, all in the index. "
        "LitSearch is test-only: no parameter here was tuned on it (doc 08 §2).",
        "",
        "Metrics: Recall@k = share of a query's gold papers in the top k; nDCG@10 with binary "
        "gains. Means over queries; the CI is a 10,000-sample percentile bootstrap.",
        "",
        "## Retrieval rows (doc 08 §4)",
        "",
        head,
        sep,
        *(_fmt_row(rows[k]) for k in ROWS if k in rows),
        "",
        "B2 (the first IVF layout, PCA-128 probing + Hamming + int8-128) is not re-run: it was "
        "rejected before export, at gold R@20 0.399 against 0.475 for B1 at 8 probes "
        "(doc 04 §8.1).",
        "",
        *_expansion_section(runs_meta),
        *(_baseline_section(rows) if profile == "sample" else []),
        *_tokenizer_section(rows, head, sep),
        "## Against the published LitSearch results",
        "",
        "LitSearch's own convention (its Table 3): R@20 on broad questions, R@5 on specific "
        "ones, by question source. A sanity check, not a like-for-like comparison: our index "
        f"adds {runs_meta['n_docs'] - 64_183:,} OpenAlex distractor papers to their 64,183, "
        f"and the published dense rows use larger models than {EMBEDDER_LABEL} "
        "(GritLM has 7B parameters).",
        "",
        "| System | " + " | ".join(c for c, *_ in PAPER_SLICES) + " |",
        "|---|" + "---|" * len(PAPER_SLICES),
        *(
            f"| {name} | " + " | ".join(f"{v:.1f}" for v in vals) + " |"
            for name, vals in {**PUBLISHED, **(slices or {})}.items()
        ),
        "",
        "## Paired comparisons",
        "",
        "Δ = system − base, mean over queries. p: two-sided paired randomisation test "
        "(10,000 sign flips); p (Holm): adjusted over all comparisons in this table. "
        "\\* p_Holm < 0.05, \\*\\* p_Holm < 0.01.",
        "",
        "| Base → system | Metric | Δ | p | p (Holm) |",
        "|---|---|---|---|---|",
        *(
            f"| {c.base} → {c.system} | {c.metric} | {c.delta:+.3f} | {c.p:.4f} | "
            f"{c.p_holm:.4f}{_stars(c.p_holm)} |"
            for c in comparisons
        ),
        "",
        "## Serving cost of the production rows (Node, local disk)",
        "",
        f"Per search: index reads p50 {prod['reads']['p50']}, p99 {prod['reads']['p99']}, "
        f"max {prod['reads']['max']} (budget 22); bytes p99 "
        f"{prod['bytes']['p99'] / 1024:.0f} KB, max {prod['bytes']['max'] / 1024:.0f} KB "
        "(a soft budget of 1,638 KB: reads already in flight complete, so a search can end "
        f"about one file over it). Searches stopped by the read budget: {prod['partial']}. "
        f"Lexical early terminations: {prod['lexical_early_stops']} of {n_q}. "
        f"Wall time p50 {prod['ms_node']['total']['p50']:.1f} ms, p99 "
        f"{prod['ms_node']['total']['p99']:.1f} ms on this PC (reads from disk included); "
        "Workers CPU time is measured on Cloudflare in step 2.8.",
        "",
    ]
    md = out_dir / f"litsearch-{profile}.md"
    md.write_text("\n".join(lines), "utf8", newline="\n")
    data = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "n_queries": n_q,
        "rows": {k: {"label": r.label, "means": r.means, "ci95": r.ci} for k, r in rows.items()},
        "comparisons": [c.__dict__ for c in comparisons],
        "litsearch_convention": {"columns": [c for c, *_ in PAPER_SLICES], **(slices or {})},
        "runs": runs_meta,
    }
    (out_dir / f"litsearch-{profile}.json").write_text(
        json.dumps(data, indent=1) + "\n", "utf8", newline="\n"
    )
    return md


def litsearch(
    skip_embed: bool = False,
    skip_runner: bool = False,
    site: Path | None = None,
    corpus: Path = SAMPLE,
) -> Path:
    ev = corpus / "eval"
    (ev / "runs").mkdir(parents=True, exist_ok=True)
    if not skip_runner:
        _runner(corpus, "prepare")
    queries = read_queries(ev / "queries.jsonl")
    qids = [q["qid"] for q in queries]
    vec_path = ev / "query-vectors.f32.npy"
    if skip_embed and vec_path.exists():
        check_tag(vec_path, query_tag())  # vectors from another model would be meaningless
        qvecs = np.load(vec_path)
    else:
        qvecs = embed_queries(queries, vec_path)
    if not skip_runner:
        exact_dense(qvecs, qids, ev / "runs" / "B.tsv", corpus=corpus)
        args = ["--site", str(site.resolve())] if site is not None else []
        if corpus == FULL:
            args.append("--production-only")
        _runner(corpus, "run", *args)
    qrels = {q["qid"]: q["gold"] for q in queries}
    labels = {**ROWS, **TOKENIZER_ROWS}
    runs = {
        name: read_run(ev / "runs" / f"{name}.tsv")
        for name in labels
        if (ev / "runs" / f"{name}.tsv").exists()
    }
    rows = evaluate(runs, labels, qrels, qids)
    comparisons = compare(rows, COMPARISONS)
    runs_meta = json.loads((ev / "runs.json").read_text("utf8"))
    slices = paper_slices(runs, qrels, queries, ["A3", "B", "B1", "C0"])
    return write_report(rows, comparisons, queries, runs_meta, slices, profile=corpus.name)
