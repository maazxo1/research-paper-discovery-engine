"""One-time document embedding on the local GPU (ADR-023), resumable.

Settings come from spike 05: BAAI/bge-m3 via sentence-transformers, fp16, CLS pooling,
L2-normalised, max_seq_length 1024 (512 measurably weakens parity with Workers AI), batch 16
(larger batches overflow the RTX 4060's 8 GB). Parity with `@cf/baai/bge-m3` was min cosine
0.9997 on 1,000 papers.

Texts are processed in length order (less padding per batch) and checkpointed in chunks of
4,096 documents, so an interrupted run resumes. Output: `vectors.f16.npy`, N x 1024 float16
in corpus order (numpy's float16 cast rounds to nearest-even, like `@rpde/codecs` f32ToF16).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

MODEL = "BAAI/bge-m3"
DIM = 1024
MAX_SEQ_LENGTH = 1024
BATCH = 16
CHUNK = 4096


def embed_texts(
    texts: Sequence[str],
    out_dir: Path,
    *,
    model_name: str = MODEL,
    dim: int = DIM,
    prompt_name: str | None = None,
) -> Path:
    """Embed `texts`; returns the path of the N x dim float16 matrix (corpus order).

    `model_name`, `dim` and `prompt_name` (a sentence-transformers prompt such as
    "document") exist for the embedder bake-off (ADR-009); the sample uses the defaults.
    """
    final = out_dir / "vectors.f16.npy"
    if final.exists():
        arr = np.load(final, mmap_mode="r")
        if arr.shape == (len(texts), dim):
            return final
        raise RuntimeError(f"{final} has shape {arr.shape}, expected {(len(texts), dim)}")

    order = np.argsort([len(t) for t in texts], kind="stable")
    chunk_dir = out_dir / "emb-chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = (len(texts) + CHUNK - 1) // CHUNK

    model = None
    start = time.monotonic()
    done = 0
    for c in range(n_chunks):
        path = chunk_dir / f"{c:05d}.npy"
        idx = order[c * CHUNK : (c + 1) * CHUNK]
        if path.exists():
            done += len(idx)
            continue
        if model is None:
            model = load_model(model_name)
        batch_texts = [texts[i] for i in idx]
        vecs = model.encode(
            batch_texts,
            batch_size=BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            **({"prompt_name": prompt_name} if prompt_name else {}),
        )
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, vecs.astype(np.float16))
        tmp.replace(path)
        done += len(idx)
        rate = done / max(1e-9, time.monotonic() - start)
        log.info("embedded %d/%d (%.0f docs/s)", done, len(texts), rate)

    out = np.lib.format.open_memmap(
        final.with_suffix(".tmp.npy"), mode="w+", dtype=np.float16, shape=(len(texts), dim)
    )
    for c in range(n_chunks):
        idx = order[c * CHUNK : (c + 1) * CHUNK]
        out[idx] = np.load(chunk_dir / f"{c:05d}.npy")
    out.flush()
    del out
    final.with_suffix(".tmp.npy").replace(final)
    for p in chunk_dir.glob("*.npy"):
        p.unlink()
    chunk_dir.rmdir()
    return final


def load_model(name: str = MODEL) -> Any:
    import torch
    from sentence_transformers import SentenceTransformer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (install with: uv sync --group gpu)")
    model = SentenceTransformer(name, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = MAX_SEQ_LENGTH
    log.info("loaded %s on %s, pooling %s", name, torch.cuda.get_device_name(0), model[1])
    return model
