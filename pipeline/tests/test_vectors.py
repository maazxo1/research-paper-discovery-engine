import json
from pathlib import Path

import numpy as np
import pytest

from rpde_pipeline import vectors
from rpde_pipeline.vectors import (
    ann_quality,
    balanced_kmeans,
    build_ivf,
    exact_top,
    ivf_search,
    quantize_i8,
    sign_codes,
)

FIXTURE = Path(__file__).parent / "fixtures" / "codecs-parity.json"


def test_encoders_match_the_typescript_codecs_exactly() -> None:
    cases = json.loads(FIXTURE.read_text())["cases"]
    assert len(cases) >= 9
    for case in cases:
        v = np.array([case["v"]], dtype=np.float64)
        q, scale = quantize_i8(v)  # type: ignore[arg-type]
        assert q[0].tolist() == case["i8"]
        assert abs(float(scale[0]) - case["scale"]) <= 1e-6 * max(1.0, case["scale"])
        assert sign_codes(v)[0].tolist() == case["code_bytes"]  # type: ignore[arg-type]
        f16 = np.array(case["v"], dtype=np.float32).astype(np.float16).view(np.uint16)
        assert f16.tolist() == case["f16"]


def clustered(n: int, d: int, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(k, d))
    x = centres[rng.integers(0, k, size=n)] + 0.35 * rng.normal(size=(n, d))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_balanced_kmeans_caps_cluster_size() -> None:
    rng = np.random.default_rng(1)
    # One huge blob and a few small ones: plain k-means would leave a giant cluster.
    big = rng.normal(size=(3000, 16)) * 0.01 + 1
    small = rng.normal(size=(300, 16))
    p = np.vstack([big, small]).astype(np.float32)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    assign = balanced_kmeans(p, 20)
    assert np.bincount(assign).max() <= 2.0 * len(p) / 20 + 1


def test_ivf_layout_and_recall_on_clustered_data() -> None:
    x = clustered(6000, 256, 40)
    years = np.random.default_rng(2).integers(2000, 2026, size=len(x)).astype(np.int64)
    ivf = build_ivf(x, years)
    assert sorted(ivf.order.tolist()) == list(range(len(x)))  # a permutation
    assert ivf.first_doc[0] == 0 and ivf.first_doc[-1] == len(x)
    assert np.all(np.diff(ivf.first_doc.astype(np.int64)) >= 0)
    # inside each cluster, years are non-increasing (cluster-major, year descending)
    for c in range(len(ivf.first_doc) - 1):
        ys = years[ivf.order[ivf.first_doc[c] : ivf.first_doc[c + 1]]]
        assert np.all(np.diff(ys) <= 0)
    assert ivf.codes.shape == (len(x), 32)
    assert ivf.centroids_q.shape[1] == 256  # centroids live in the full space
    q = ann_quality(ivf, x, n_queries=50)
    assert q.at_10_in_100 > 0.8
    assert 0 < q.at_100_in_100 <= q.at_10_in_100 + 0.2


def test_asymmetric_rescoring_ranks_like_the_signed_dot_product() -> None:
    # Σ q_i over set bits = (q · sign(x) + Σ q_i) / 2: the same order as q · sign(x).
    x = clustered(2000, 64, 4, seed=3)
    years = np.zeros(len(x), dtype=np.int64)
    ivf = build_ivf(x, years)
    q = x[17]
    k = len(ivf.first_doc) - 1
    got = ivf_search(ivf, q, nprobe=k, top=50)  # probe everything: pure rescoring
    signs = np.where(np.unpackbits(ivf.codes, axis=1, bitorder="little")[:, :64] > 0, 1.0, -1.0)
    want = np.argsort(-(signs @ q), kind="stable")[:50]
    assert got.tolist() == want.tolist()


def test_ivf_parity_fixture_is_current() -> None:
    # The TypeScript dense engine replays this fixture; regenerate it when the search changes:
    #   uv run python tests/ivf_parity.py
    import ivf_parity

    assert ivf_parity.PATH.read_text(encoding="utf-8") == ivf_parity.dumps(ivf_parity.make())


def test_training_sample_is_the_one_faiss_would_draw() -> None:
    # faiss subsamples a too-large training set itself. Drawing the same rows first must give
    # the same centroids, so bounding the memory does not change the index.
    import faiss

    x, k, seed = clustered(9000, 32, 20), 10, 1234
    whole = faiss.Kmeans(32, k, niter=25, spherical=True, seed=seed)
    whole.train(x)
    rows = vectors._training_rows(len(x), k, seed)
    assert not isinstance(rows, slice)
    assert len(rows) == len(set(rows.tolist())) == vectors.TRAIN_PER_CENTROID * k
    sampled = faiss.Kmeans(32, k, niter=25, spherical=True, seed=seed)
    sampled.train(x[rows])
    assert np.array_equal(whole.centroids, sampled.centroids)


def test_a_float16_memory_map_in_small_blocks_builds_the_same_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x16 = clustered(5000, 64, 30).astype(np.float16)
    years = np.random.default_rng(4).integers(2000, 2026, size=len(x16)).astype(np.int64)
    whole = build_ivf(x16.astype(np.float32), years, docs_per_cluster=100)
    whole_quality = ann_quality(whole, x16.astype(np.float32), n_queries=40)
    np.save(tmp_path / "v.npy", x16)
    monkeypatch.setattr(vectors, "ROW_CHUNK", 1024)
    mapped = np.load(tmp_path / "v.npy", mmap_mode="r")
    blocked = build_ivf(mapped, years, docs_per_cluster=100)
    for field in ("order", "first_doc", "centroids_q", "centroids_scale", "codes"):
        assert np.array_equal(getattr(whole, field), getattr(blocked, field)), field
    assert ann_quality(blocked, mapped, n_queries=40) == whole_quality


def test_exact_top_matches_a_full_sort_and_breaks_ties_by_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = clustered(700, 16, 5, seed=6)
    x[650] = x[600] = x[3]  # equal scores in different blocks
    rows = np.array([3, 10, 600, 699])
    monkeypatch.setattr(vectors, "ROW_CHUNK", 128)
    got = exact_top(x, rows, 20)
    assert got[0, :2].tolist() == [600, 650]
    assert got[2, :2].tolist() == [3, 650]
    for r, near in zip(rows, got, strict=True):
        scores = x @ x[r]
        assert r not in near
        want = np.sort(np.delete(scores, r))[::-1][:20]
        assert np.allclose(scores[near], want, atol=1e-6)
    assert exact_top(x[:5], np.array([0]), 20).shape == (1, 4)  # fewer rows than asked
