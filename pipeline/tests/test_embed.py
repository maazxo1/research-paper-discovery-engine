"""The embedder spec and the vector-cache tags (ADR-030). No GPU: only cache reuse is tested."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rpde_pipeline.embed import (
    BGE_M3,
    EMBEDDER,
    QWEN3,
    QWEN3_INSTRUCTION,
    check_tag,
    embed_texts,
    matrix_tag,
    tag_path,
    write_tag,
)

REPO = Path(__file__).resolve().parents[2]


def _cached(tmp_path: Path, n: int, tag: dict[str, object] | None) -> Path:
    p = tmp_path / "vectors.f16.npy"
    np.save(p, np.zeros((n, 1024), dtype=np.float16))
    if tag is not None:
        write_tag(p, tag)
    return p


def test_production_embedder_is_qwen3_with_its_query_instruction() -> None:
    assert EMBEDDER is QWEN3
    assert QWEN3.workers_ai == "@cf/qwen/qwen3-embedding-0.6b"
    assert QWEN3.query_instruction == QWEN3_INSTRUCTION
    assert BGE_M3.query_instruction is None


def test_worker_pins_the_same_model_and_instruction() -> None:
    """The Worker's constants (apps/worker/src/embedder.ts) must equal the pipeline's."""
    src = (REPO / "apps/worker/src/embedder.ts").read_text(encoding="utf-8")
    models = (REPO / "apps/worker/src/ai/models.ts").read_text(encoding="utf-8")
    assert f'embed: "{EMBEDDER.workers_ai}",' in models
    assert "export const EMBED_MODEL = MODELS.embed;" in src
    assert f'"{EMBEDDER.query_instruction}"' in src
    assert f"export const EMBED_DIM = {EMBEDDER.dim};" in src


def test_reuses_a_matrix_with_the_same_tag(tmp_path: Path) -> None:
    p = _cached(tmp_path, 3, matrix_tag(QWEN3.hf_name, 1024, None))
    assert embed_texts(["a", "b", "c"], tmp_path, model_name=QWEN3.hf_name, dim=1024) == p


def test_refuses_a_same_shape_matrix_from_another_model(tmp_path: Path) -> None:
    _cached(tmp_path, 3, matrix_tag(BGE_M3.hf_name, 1024, None))
    with pytest.raises(RuntimeError, match="embedded with"):
        embed_texts(["a", "b", "c"], tmp_path, model_name=QWEN3.hf_name, dim=1024)


def test_refuses_an_untagged_matrix(tmp_path: Path) -> None:
    _cached(tmp_path, 3, None)
    with pytest.raises(RuntimeError, match=r"no vectors\.f16\.meta\.json"):
        embed_texts(["a", "b", "c"], tmp_path, model_name=QWEN3.hf_name, dim=1024)


def test_prompt_is_part_of_the_tag(tmp_path: Path) -> None:
    p = _cached(tmp_path, 1, matrix_tag(QWEN3.hf_name, 1024, "query"))
    check_tag(p, matrix_tag(QWEN3.hf_name, 1024, "query"))
    with pytest.raises(RuntimeError):
        check_tag(p, matrix_tag(QWEN3.hf_name, 1024, None))


def test_refuses_to_resume_chunks_of_another_model(tmp_path: Path) -> None:
    (tmp_path / "emb-chunks.meta.json").write_text(
        json.dumps(matrix_tag(BGE_M3.hf_name, 1024, None)), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="another model"):
        embed_texts(["a"], tmp_path, model_name=QWEN3.hf_name, dim=1024)


def test_tag_path_sits_beside_the_matrix(tmp_path: Path) -> None:
    assert tag_path(tmp_path / "vectors.f16.npy") == tmp_path / "vectors.f16.meta.json"
    assert tag_path(tmp_path / "query-vectors.f32.npy").name == "query-vectors.f32.meta.json"
