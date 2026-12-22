"""Spike 05: local GPU vs Workers AI embedding parity for bge-m3 (ADR-023 gate).

1. Embeds the same 1,000 arXiv title+abstract texts and 50 short queries on Workers AI
   (through the throwaway rpde-spike-ai Worker) and locally on the GPU.
2. Reports per-item cosine (gate: mean >= 0.99, min >= 0.97), top-10 neighbour overlap, and
   local throughput extrapolated to 1M papers.
Workers AI vectors are cached in data/spike/ so re-runs spend no neurons.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

DATA = Path(__file__).parents[2] / "data/spike"
WORKER = "https://rpde-spike-ai.maazmalikmm7.workers.dev/embed"
BATCH = 16


def workers_ai(texts: list[str], cache: Path) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    out: list[list[float]] = []
    neurons = 0.0
    for i in range(0, len(texts), BATCH):
        body = json.dumps({"model": "bge-m3", "texts": texts[i : i + BATCH], "full": True}).encode()
        req = urllib.request.Request(
            WORKER,
            data=body,
            method="POST",
            headers={"content-type": "application/json", "user-agent": "rpde-pipeline/0.1"},
        )
        with urllib.request.urlopen(req, timeout=120) as res:  # noqa: S310
            j = json.load(res)
        out.extend(j["data"])
        neurons += j["meta"]["meta"]["neurons"]
    arr = np.asarray(out, dtype=np.float32)
    np.save(cache, arr)
    print(f"workers ai: {len(texts)} texts, {neurons:.1f} neurons")
    return arr


def normalise(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main() -> None:
    from sentence_transformers import SentenceTransformer

    papers = json.loads((DATA / "arxiv-1000.json").read_text(encoding="utf-8"))
    docs = [f"{p['title']}. {p['abstract']}" for p in papers]
    queries = [" ".join(p["title"].split()[:6]) for p in papers[:50]]

    cf_docs = normalise(workers_ai(docs, DATA / "cf-bge-m3-docs.npy"))
    cf_q = normalise(workers_ai(queries, DATA / "cf-bge-m3-queries.npy"))

    model = SentenceTransformer(
        "BAAI/bge-m3", device="cuda", model_kwargs={"torch_dtype": "float16"}
    )
    print("local pooling:", model[1], "max_seq_length:", model.max_seq_length)
    model.encode(docs[:32], batch_size=32)  # warm-up
    configs = [tuple(map(int, c.split(":"))) for c in sys.argv[1:]] or [(8192, 64), (512, 64)]
    for max_len, batch in configs:
        model.max_seq_length = max_len
        t = time.perf_counter()
        loc = model.encode(docs, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True)
        dt = time.perf_counter() - t
        loc_q = model.encode(
            queries, batch_size=64, normalize_embeddings=True, convert_to_numpy=True
        )
        cos = np.sum(loc * cf_docs, axis=1)
        qcos = np.sum(loc_q * cf_q, axis=1)
        top_cf = np.argsort(-(cf_q @ cf_docs.T), axis=1)[:, :10]
        top_lo = np.argsort(-(loc_q @ loc.T), axis=1)[:, :10]
        overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top_cf, top_lo, strict=True)])
        print(
            f"max_seq_length={max_len} batch={batch}: docs cos mean {cos.mean():.5f} min {cos.min():.5f} | "
            f"queries cos mean {qcos.mean():.5f} min {qcos.min():.5f} | top-10 overlap {overlap:.3f} | "
            f"{len(docs) / dt:.0f} docs/s -> 1M in {1e6 / (len(docs) / dt) / 3600:.2f} h"
        )


if __name__ == "__main__":
    main()
