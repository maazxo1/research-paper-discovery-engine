"""Spike 05b: local GPU vs Workers AI embedding parity for Qwen3-Embedding-0.6B (ADR-009/023).

Same gate as spike 05 (mean cosine >= 0.99, min >= 0.97), run on what will actually be
served:

* Papers: 1,000 random papers of the sample corpus. The local side is the *cached index
  matrix* (out/sample/bakeoff/qwen3-embedding-0.6b/vectors.f16.npy, no prompt, max 1024
  tokens); the Workers AI side sends the same text as `documents` (the daily delta path).
* Queries: 200 short title-derived queries (no LitSearch text: that set is test-only).
  Local uses the sentence-transformers "query" prompt; Workers AI sends `queries` with the
  instruction pinned explicitly (what the Worker does).
* Serving check: top-10 overlap of (Workers AI query x local papers) against
  (local query x local papers) over the 1,000 papers, i.e. production ranking vs the
  bake-off ranking.

Workers AI vectors are cached in data/spike/ so re-runs spend no neurons.
Run: `uv run --group gpu python spikes/spike05b_qwen3_parity.py` in pipeline/.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from rpde_pipeline.eval.bakeoff import BAKEOFF, _corpus_texts

DATA = Path(__file__).parents[2] / "data/spike"
WORKER = "https://rpde-spike-ai.maazmalikmm7.workers.dev/embed"
HF_MODEL = "Qwen/Qwen3-Embedding-0.6B"
#: Must equal apps/worker/src/embed.ts QWEN3_QUERY_INSTRUCTION and the model card prompt.
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
N_DOCS, N_QUERIES, BATCH, SEED = 1_000, 200, 16, 20261223


def workers_ai(texts: list[str], field: str, cache: Path) -> tuple[np.ndarray, float, int]:
    if cache.exists():
        meta = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
        return np.load(cache), float(meta["neurons"]), int(meta["tokens"])
    out: list[list[float]] = []
    neurons, tokens = 0.0, 0
    for i in range(0, len(texts), BATCH):
        body: dict[str, object] = {
            "model": "qwen3-0.6b",
            "field": field,
            "texts": texts[i : i + BATCH],
            "full": True,
        }
        if field == "queries":
            body["instruction"] = INSTRUCTION
        req = urllib.request.Request(
            WORKER,
            data=json.dumps(body).encode(),
            method="POST",
            headers={"content-type": "application/json", "user-agent": "rpde-pipeline/0.1"},
        )
        with urllib.request.urlopen(req, timeout=120) as res:  # noqa: S310
            j = json.load(res)
        if "data" not in j:
            raise RuntimeError(f"Workers AI error: {j}")
        out.extend(j["data"])
        neurons += j["meta"]["usage"]["neurons"]
        tokens += j["meta"]["usage"]["prompt_tokens"]
    arr = np.asarray(out, dtype=np.float32)
    np.save(cache, arr)
    cache.with_suffix(".json").write_text(
        json.dumps({"neurons": neurons, "tokens": tokens}), encoding="utf-8"
    )
    return arr, neurons, tokens


def normalise(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def overlap10_pair(q_a: np.ndarray, d_a: np.ndarray, q_b: np.ndarray, d_b: np.ndarray) -> float:
    """Mean share of top-10 papers that two (query, paper) vector sets agree on."""
    top_a = np.argsort(-(q_a @ d_a.T), axis=1)[:, :10]
    top_b = np.argsort(-(q_b @ d_b.T), axis=1)[:, :10]
    return float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top_a, top_b, strict=True)]))


def main() -> None:
    from rpde_pipeline.embed import BATCH as LOCAL_BATCH
    from rpde_pipeline.embed import load_model

    texts = _corpus_texts()
    matrix = np.load(BAKEOFF / "qwen3-embedding-0.6b" / "vectors.f16.npy", mmap_mode="r")
    if matrix.shape[0] != len(texts):
        raise RuntimeError(f"index matrix {matrix.shape} does not match {len(texts)} papers")
    rng = np.random.default_rng(SEED)
    picks = rng.choice(len(texts), N_DOCS + N_QUERIES, replace=False)
    doc_idx, q_idx = np.sort(picks[:N_DOCS]), picks[N_DOCS:]
    docs = [texts[i] for i in doc_idx]
    # "Title. Abstract": the query is the first 6 words of another paper's title.
    queries = [" ".join(texts[i].split(". ", 1)[0].split()[:6]) for i in q_idx]

    DATA.mkdir(parents=True, exist_ok=True)
    cf_d, d_neurons, d_tokens = workers_ai(docs, "documents", DATA / "cf-qwen3-docs.npy")
    cf_q, q_neurons, q_tokens = workers_ai(queries, "queries", DATA / "cf-qwen3-queries.npy")
    cf_d, cf_q = normalise(cf_d), normalise(cf_q)

    loc_d = normalise(np.asarray(matrix[doc_idx], dtype=np.float32))
    model = load_model(HF_MODEL)
    prompt = model.prompts.get("query", "")
    if prompt != f"Instruct: {INSTRUCTION}\nQuery:":
        raise RuntimeError(f"local query prompt differs from the pinned instruction: {prompt!r}")
    loc_q = np.asarray(
        model.encode(
            queries,
            prompt_name="query",
            batch_size=LOCAL_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ),
        dtype=np.float32,
    )
    tok = model.tokenizer
    lens = np.array([len(tok(t)["input_ids"]) for t in docs])

    dcos = np.sum(loc_d * cf_d, axis=1)
    qcos = np.sum(loc_q * cf_q, axis=1)
    long = lens > model.max_seq_length
    report = {
        "docs": {"n": N_DOCS, "cos_mean": float(dcos.mean()), "cos_min": float(dcos.min())},
        "docs_over_max_seq_length": {
            "n": int(long.sum()),
            "cos_min": float(dcos[long].min()) if long.any() else None,
        },
        "queries": {"n": N_QUERIES, "cos_mean": float(qcos.mean()), "cos_min": float(qcos.min())},
        "top10_overlap_cf_query_vs_local_query": overlap10_pair(cf_q, loc_d, loc_q, loc_d),
        # Full delta path: Workers AI query x Workers AI papers vs both local.
        "top10_overlap_all_cf_vs_all_local": overlap10_pair(cf_q, cf_d, loc_q, loc_d),
        "neurons": {"docs": d_neurons, "queries": q_neurons},
        "tokens_mean": {"docs": d_tokens / N_DOCS, "queries": q_tokens / N_QUERIES},
        "local_max_seq_length": model.max_seq_length,
    }
    gate = (
        min(report["docs"]["cos_mean"], report["queries"]["cos_mean"]) >= 0.99
        and min(report["docs"]["cos_min"], report["queries"]["cos_min"]) >= 0.97
    )
    report["gate_passed"] = gate
    print(json.dumps(report, indent=2))
    (DATA / "spike05b-qwen3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.exit(0 if gate else 1)


if __name__ == "__main__":
    main()
