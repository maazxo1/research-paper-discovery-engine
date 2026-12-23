"""Embedder bake-off (doc 08 §5, ADR-009) on the sample corpus.

Candidates are open-weight models that also run on Workers AI, so the winner can embed
queries and new papers there at $0 while the corpus is embedded once on the local GPU
(ADR-023). Protocol: exact dense retrieval (no IVF) over every paper for the LitSearch
queries, so only the model differs. Selection: quality first, then index size, then
neurons per query.

`rpde eval bakeoff` embeds what is missing (resumable, cached under out/sample/bakeoff/),
then writes docs/results/embedder-bakeoff.md.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.config import SAMPLE
from rpde_pipeline.eval.litsearch import (
    EVAL,
    RESULTS,
    _git_sha,
    exact_dense,
    read_queries,
    read_run,
)
from rpde_pipeline.eval.metrics import holm, ndcg_at, randomization_test, recall_at

log = logging.getLogger("rpde.bakeoff")

BAKEOFF = SAMPLE / "bakeoff"
THROUGHPUT_DOCS = 2_048


@dataclass(frozen=True)
class Candidate:
    key: str
    hf_name: str
    dim: int
    workers_ai: str
    #: Workers AI price, neurons per million input tokens (pricing page, 2026-12-14).
    neurons_per_m_tokens: float | None
    query_prompt: str | None = None
    doc_prompt: str | None = None
    gated: bool = False


CANDIDATES: list[Candidate] = [
    Candidate("bge-m3", "BAAI/bge-m3", 1024, "@cf/baai/bge-m3", 1075),
    # Qwen3-Embedding is instruction-aware on the query side only (model card); its
    # sentence-transformers config names that prompt "query".
    Candidate(
        "qwen3-embedding-0.6b",
        "Qwen/Qwen3-Embedding-0.6B",
        1024,
        "@cf/qwen/qwen3-embedding-0.6b",
        1075,
        query_prompt="query",
    ),
    # Gated on Hugging Face (licence acceptance + HF_TOKEN); its Workers AI listing could not
    # be confirmed by name, so its neuron rate is left unknown.
    Candidate(
        "embeddinggemma-300m",
        "google/embeddinggemma-300m",
        768,
        "unconfirmed",
        None,
        query_prompt="query",
        doc_prompt="document",
        gated=True,
    ),
]


def _available(c: Candidate) -> bool:
    return not c.gated or bool(os.environ.get("HF_TOKEN"))


def _corpus_texts() -> list[str]:
    from rpde_pipeline.corpus import read_corpus

    return [p.embed_text for p in read_corpus(SAMPLE / "corpus.parquet")]


def corpus_vectors(c: Candidate, texts: Sequence[str]) -> Path:
    """The candidate's corpus matrix, embedding it if needed. The production embedder reuses
    the sample's matrix; the tag check in embed_texts rejects a matrix from another model."""
    from rpde_pipeline.embed import EMBEDDER, embed_texts

    if c.hf_name == EMBEDDER.hf_name and c.doc_prompt is None:
        return embed_texts(texts, SAMPLE, model_name=c.hf_name, dim=c.dim)
    out = BAKEOFF / c.key
    out.mkdir(parents=True, exist_ok=True)
    return embed_texts(texts, out, model_name=c.hf_name, dim=c.dim, prompt_name=c.doc_prompt)


def query_vectors_and_stats(
    c: Candidate, queries: Sequence[str], sample_docs: Sequence[str]
) -> tuple[np.ndarray, dict[str, float]]:
    """Query vectors, plus token counts and document throughput on this GPU."""
    import torch

    from rpde_pipeline.embed import BATCH, load_model

    model = load_model(c.hf_name)
    kw: dict[str, Any] = {"prompt_name": c.query_prompt} if c.query_prompt else {}
    q = np.asarray(
        model.encode(
            list(queries),
            batch_size=BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            **kw,
        ),
        dtype=np.float32,
    )
    tok = model.tokenizer
    q_texts = [model.prompts.get(c.query_prompt, "") + t if c.query_prompt else t for t in queries]
    q_tokens = float(np.mean([len(tok(t)["input_ids"]) for t in q_texts]))
    d_tokens = float(
        np.mean([min(len(tok(t)["input_ids"]), model.max_seq_length) for t in sample_docs])
    )
    dkw: dict[str, Any] = {"prompt_name": c.doc_prompt} if c.doc_prompt else {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.encode(
        list(sample_docs),
        batch_size=BATCH,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        **dkw,
    )
    torch.cuda.synchronize()
    docs_per_s = len(sample_docs) / (time.perf_counter() - t0)
    del model
    torch.cuda.empty_cache()
    return q, {"query_tokens": q_tokens, "doc_tokens": d_tokens, "docs_per_s": docs_per_s}


def bakeoff() -> Path:
    BAKEOFF.mkdir(parents=True, exist_ok=True)
    queries = read_queries()
    qids = [q["qid"] for q in queries]
    qrels = {q["qid"]: q["gold"] for q in queries}
    texts = _corpus_texts()
    rng = np.random.default_rng(0)
    sample_docs = [texts[i] for i in rng.choice(len(texts), THROUGHPUT_DOCS, replace=False)]
    dense_texts = [q["dense_text"] or q["query"] for q in queries]

    results: dict[str, dict[str, Any]] = {}
    per_query: dict[str, dict[str, np.ndarray]] = {}
    skipped: list[str] = []
    for c in CANDIDATES:
        if not _available(c):
            log.warning("%s is gated: set HF_TOKEN after accepting its licence", c.hf_name)
            skipped.append(c.key)
            continue
        vectors = corpus_vectors(c, texts)
        qv, stats = query_vectors_and_stats(c, dense_texts, sample_docs)
        run_path = BAKEOFF / f"{c.key}.tsv"
        exact_dense(qv, qids, run_path, vectors=vectors)
        run = read_run(run_path)
        m = {
            "R@5": recall_at(run, qrels, qids, 5),
            "R@20": recall_at(run, qrels, qids, 20),
            "nDCG@10": ndcg_at(run, qrels, qids, 10),
            "R@100": recall_at(run, qrels, qids, 100),
        }
        per_query[c.key] = m
        rate = c.neurons_per_m_tokens
        results[c.key] = {
            "hf_name": c.hf_name,
            "workers_ai": c.workers_ai,
            "dim": c.dim,
            "means": {k: float(v.mean()) for k, v in m.items()},
            **stats,
            "code_bytes_per_doc": c.dim // 8,
            "neurons_per_1k_queries": None
            if rate is None
            else stats["query_tokens"] * 1000 / 1e6 * rate,
            "neurons_per_1k_papers": None
            if rate is None
            else stats["doc_tokens"] * 1000 / 1e6 * rate,
        }
        log.info("%s: %s", c.key, results[c.key]["means"])

    comparisons = []
    keys = [k for k in results if k != "bge-m3"]
    raw = [
        (k, metric, randomization_test(per_query["bge-m3"][metric], per_query[k][metric]))
        for k in keys
        for metric in ("R@20", "nDCG@10")
        if "bge-m3" in per_query
    ]
    for (k, metric, p), ph in zip(raw, holm([r[2] for r in raw]), strict=True):
        delta = float((per_query[k][metric] - per_query["bge-m3"][metric]).mean())
        comparisons.append({"system": k, "metric": metric, "delta": delta, "p": p, "p_holm": ph})
    return write_report(results, comparisons, skipped, len(queries))


def write_report(
    results: dict[str, dict[str, Any]],
    comparisons: list[dict[str, Any]],
    skipped: list[str],
    n_queries: int,
) -> Path:
    def neurons(v: float | None) -> str:
        return "unknown" if v is None else f"{v:.1f}"

    lines = [
        "# Embedder bake-off: sample corpus (ADR-009)",
        "",
        f"Generated by `uv run rpde eval bakeoff` on {datetime.now(UTC):%Y-%m-%d} at commit "
        f"`{_git_sha()}`. Exact dense retrieval (float cosine over all "
        f"{len(_corpus_texts()):,} papers, no IVF) for the {n_queries} LitSearch queries, so "
        "only the model differs. Documents are embedded on the local GPU (fp16, max 1,024 "
        "tokens); queries use the parser's dense text with each model's own query prompt.",
        "",
        "| Model | Dim | R@5 | R@20 | nDCG@10 | R@100 | Code bytes/paper | "
        "Neurons/1k queries | Neurons/1k new papers | GPU papers/s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, r in results.items():
        mm = r["means"]
        lines.append(
            f"| {k} | {r['dim']} | {mm['R@5']:.3f} | {mm['R@20']:.3f} | {mm['nDCG@10']:.3f} | "
            f"{mm['R@100']:.3f} | {r['code_bytes_per_doc']} | "
            f"{neurons(r['neurons_per_1k_queries'])} | {neurons(r['neurons_per_1k_papers'])} | "
            f"{r['docs_per_s']:.0f} |"
        )
    lines += [
        "",
        "Neurons use the Workers AI pricing page (2026-12-14): bge-m3 and "
        "qwen3-embedding-0.6b both cost 1,075 neurons per million input tokens. Token counts "
        "come from each model's tokenizer on these queries (with its query prompt) and on "
        f"{THROUGHPUT_DOCS:,} random papers; GPU papers/s is an RTX 4060 at fp16, batch 16.",
        "",
    ]
    if comparisons:
        lines += [
            "## Against bge-m3 (paired randomisation test, 10,000 sign flips, Holm)",
            "",
            "| Model | Metric | Δ vs bge-m3 | p | p (Holm) |",
            "|---|---|---|---|---|",
            *(
                f"| {c['system']} | {c['metric']} | {c['delta']:+.3f} | {c['p']:.4f} | "
                f"{c['p_holm']:.4f} |"
                for c in comparisons
            ),
            "",
        ]
    if skipped:
        lines += [
            "## Not run",
            "",
            *(
                f"- **{k}**: its weights are gated on Hugging Face. Accept the licence with a "
                "free account, set `HF_TOKEN`, and rerun `rpde eval bakeoff` (cached models are "
                "not re-embedded)."
                for k in skipped
            ),
            "",
        ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    md = RESULTS / "embedder-bakeoff.md"
    md.write_text("\n".join(lines), "utf8", newline="\n")
    (RESULTS / "embedder-bakeoff.json").write_text(
        json.dumps({"results": results, "comparisons": comparisons, "skipped": skipped}, indent=1)
        + "\n",
        "utf8",
        newline="\n",
    )
    return md


__all__ = ["CANDIDATES", "EVAL", "bakeoff"]
