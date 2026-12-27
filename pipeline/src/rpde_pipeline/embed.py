"""One-time document embedding on the local GPU (ADR-023), resumable.

The model is `EMBEDDER` (ADR-009 as amended by ADR-030: Qwen3-Embedding-0.6B, chosen by the
embedder bake-off). Settings come from spikes 05/05b: sentence-transformers, fp16,
L2-normalised, max_seq_length 1024 (512 measurably weakens parity with Workers AI), batch 16
(larger batches overflow the RTX 4060's 8 GB). Workers AI does not cut at 1024, so the few
papers over that (0.08%) are embedded again one by one at full length (ADR-046). Papers get
no prompt; queries get the model's instruction, here and on Workers AI. Parity with
`@cf/qwen/qwen3-embedding-0.6b` was min cosine 0.9967 on 1,000 papers and 0.9995 on 200
queries (spike 05b).

Texts are processed in length order (less padding per batch) and checkpointed in chunks of
4,096 documents, so an interrupted run resumes. Output: `vectors.f16.npy`, N x 1024 float16
in corpus order (numpy's float16 cast rounds to nearest-even, like `@rpde/codecs` f32ToF16).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

MAX_SEQ_LENGTH = 1024
#: For papers over MAX_SEQ_LENGTH tokens; longer than any abstract in the corpus.
LONG_SEQ_LENGTH = 8192
BATCH = 16
CHUNK = 4096


@dataclass(frozen=True)
class EmbedderSpec:
    """An embedding model as both sides use it: locally (papers) and on Workers AI (queries)."""

    #: Hugging Face id, loaded by sentence-transformers on the local GPU.
    hf_name: str
    #: Workers AI id; written to the manifest and checked by the Worker (embedder.ts).
    workers_ai: str
    dim: int
    #: sentence-transformers prompt name for queries, or None.
    query_prompt: str | None = None
    #: The instruction text that prompt carries; the Worker pins the same (QUERY_INSTRUCTION).
    query_instruction: str | None = None


QWEN3_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
QWEN3 = EmbedderSpec(
    "Qwen/Qwen3-Embedding-0.6B",
    "@cf/qwen/qwen3-embedding-0.6b",
    1024,
    query_prompt="query",
    query_instruction=QWEN3_INSTRUCTION,
)
BGE_M3 = EmbedderSpec("BAAI/bge-m3", "@cf/baai/bge-m3", 1024)
#: The production embedder.
EMBEDDER = QWEN3
MODEL = EMBEDDER.hf_name
DIM = EMBEDDER.dim


def matrix_tag(model_name: str, dim: int, prompt_name: str | None) -> dict[str, Any]:
    """What a cached vector matrix was computed with; reuse requires an exact match."""
    return {
        "model": model_name,
        "dim": dim,
        "prompt_name": prompt_name,
        "max_seq_length": MAX_SEQ_LENGTH,
        "dtype": "float16",
        "normalized": True,
    }


def paper_tag() -> dict[str, Any]:
    """Tag of the production paper matrix: no prompt, long papers at full length."""
    return matrix_tag(MODEL, DIM, None) | {"max_seq_length": LONG_SEQ_LENGTH}


def tag_path(matrix: Path) -> Path:
    return matrix.with_name(matrix.name.removesuffix(".npy") + ".meta.json")


def check_tag(matrix: Path, expected: dict[str, Any]) -> None:
    """Refuse a cached matrix from another model or setting: two models' vectors have the
    same shape, so a shape check alone would silently reuse the wrong ones."""
    tp = tag_path(matrix)
    if not tp.exists():
        raise RuntimeError(f"{matrix} has no {tp.name}; delete it to re-embed")
    found = json.loads(tp.read_text(encoding="utf-8"))
    if found != expected:
        raise RuntimeError(f"{matrix} was embedded with {found}, expected {expected}")


def write_tag(matrix: Path, tag: dict[str, Any]) -> None:
    tag_path(matrix).write_text(json.dumps(tag, indent=1) + "\n", encoding="utf-8")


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
    The matrix is tagged (`vectors.f16.meta.json`) and only reused for the same tag.
    Production paper vectors then get their long papers at full length (`embed_long`).
    """
    production = (model_name, dim, prompt_name) == (MODEL, DIM, None)
    final = out_dir / "vectors.f16.npy"
    tag = matrix_tag(model_name, dim, prompt_name)
    if final.exists():
        arr = np.load(final, mmap_mode="r")
        if arr.shape == (len(texts), dim):
            return embed_long(texts, final) if production else _checked(final, tag)
        raise RuntimeError(f"{final} has shape {arr.shape}, expected {(len(texts), dim)}")
    # Chunks from an interrupted run are only resumed for the same tag.
    chunk_tag = out_dir / "emb-chunks.meta.json"
    if chunk_tag.exists() and json.loads(chunk_tag.read_text(encoding="utf-8")) != tag:
        raise RuntimeError(f"{out_dir / 'emb-chunks'} belongs to another model; delete it")

    order = np.argsort([len(t) for t in texts], kind="stable")
    chunk_dir = out_dir / "emb-chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_tag.write_text(json.dumps(tag), encoding="utf-8")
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
    write_tag(final, tag)  # before the rename: a crash leaves a tag, never an untagged matrix
    final.with_suffix(".tmp.npy").replace(final)
    for p in chunk_dir.glob("*.npy"):
        p.unlink()
    chunk_dir.rmdir()
    chunk_tag.unlink()
    return embed_long(texts, final) if production else final


def _checked(matrix: Path, tag: dict[str, Any]) -> Path:
    check_tag(matrix, tag)
    return matrix


def embed_long(texts: Sequence[str], matrix: Path) -> Path:
    """Replace the vectors of papers cut at MAX_SEQ_LENGTH by full-length ones, in place.

    The tag changes last, so an interrupted run is simply repeated.
    """
    tp = tag_path(matrix)
    if tp.exists() and json.loads(tp.read_text(encoding="utf-8")) == paper_tag():
        return matrix
    check_tag(matrix, matrix_tag(MODEL, DIM, None))
    # A token is at least one byte, so shorter texts cannot be over the limit.
    maybe = [i for i, t in enumerate(texts) if len(t.encode()) >= MAX_SEQ_LENGTH]
    if maybe:
        long = _over_limit(texts, maybe)
        log.info("%d papers are over %d tokens", len(long), MAX_SEQ_LENGTH)
        if long:
            model = load_model(MODEL)
            model.max_seq_length = LONG_SEQ_LENGTH
            with _low_memory_attention():
                vecs = model.encode(
                    [texts[i] for i in long],
                    batch_size=1,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            out = np.load(matrix, mmap_mode="r+")
            out[long] = vecs.astype(np.float16)
            out.flush()
            del out
    write_tag(matrix, paper_tag())
    return matrix


@contextmanager
def _low_memory_attention() -> Iterator[None]:
    """Keep one 7,000-token text at 1.3 GB instead of overflowing 8 GB.

    Windows builds of PyTorch have no flash attention, and its other lean kernel needs as many
    key heads as query heads. transformers only expands them when told not to group them.
    """
    import transformers.integrations.sdpa_attention as sdpa
    from torch.nn.attention import SDPBackend, sdpa_kernel

    grouped = sdpa.use_gqa_in_sdpa
    sdpa.use_gqa_in_sdpa = lambda *_a, **_k: False
    try:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            yield
    finally:
        sdpa.use_gqa_in_sdpa = grouped


def _over_limit(texts: Sequence[str], rows: Sequence[int]) -> list[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    out: list[int] = []
    for b in range(0, len(rows), CHUNK):
        part = rows[b : b + CHUNK]
        ids = tok([texts[i] for i in part])["input_ids"]
        out += [i for i, x in zip(part, ids, strict=True) if len(x) > MAX_SEQ_LENGTH]
    return out


def load_model(name: str = MODEL) -> Any:
    import torch
    from sentence_transformers import SentenceTransformer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (install with: uv sync --group gpu)")
    model = SentenceTransformer(name, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = MAX_SEQ_LENGTH
    log.info("loaded %s on %s, pooling %s", name, torch.cuda.get_device_name(0), model[1])
    return model
