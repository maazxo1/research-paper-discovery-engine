import json
from pathlib import Path

import numpy as np

from rpde_pipeline.vectors import (
    balanced_kmeans,
    build_ivf,
    fit_pca,
    quantize_i8,
    recall_at_100,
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
    pca = fit_pca(x, dim=32)
    ivf = build_ivf(x, pca, years)
    assert sorted(ivf.order.tolist()) == list(range(len(x)))  # a permutation
    assert ivf.first_doc[0] == 0 and ivf.first_doc[-1] == len(x)
    assert np.all(np.diff(ivf.first_doc.astype(np.int64)) >= 0)
    # inside each cluster, years are non-increasing (cluster-major, year descending)
    for c in range(len(ivf.first_doc) - 1):
        ys = years[ivf.order[ivf.first_doc[c] : ivf.first_doc[c + 1]]]
        assert np.all(np.diff(ys) <= 0)
    assert ivf.codes.shape == (len(x), 32)
    assert recall_at_100(ivf, pca, x, n_queries=50) > 0.6
