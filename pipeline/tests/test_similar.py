import numpy as np
import pytest

from rpde_pipeline import similar
from rpde_pipeline.similar import (
    Blend,
    Pairs,
    bucket2,
    candidate_pairs,
    citation_profiles,
    compute_similar,
    dense_topk,
    emb_scorer,
    fit_logistic,
    holdout_edges,
    ranking_metrics,
    select_similar,
    sparse_topk,
)

rng = np.random.default_rng(0)


def _graph(n: int = 300, m: int = 3_000) -> tuple[np.ndarray, np.ndarray]:
    s = rng.integers(0, n, m)
    d = rng.integers(0, n, m)
    key = np.unique(s[s != d] * n + d[s != d])
    return key // n, key % n


def test_profiles_match_brute_force_cosine() -> None:
    n = 300
    src, dst = _graph(n)
    cocite, coupling = citation_profiles(n, src, dst)
    a = np.zeros((n, n))
    a[src, dst] = 1
    idf_in = np.log(n / (1 + a.sum(0)))
    idf_out = np.log(n / (1 + a.sum(1)))
    for got, raw in ((coupling, a * idf_in), (cocite, a.T * idf_out)):
        norm = np.linalg.norm(raw, axis=1, keepdims=True)
        x = np.divide(raw, norm, out=np.zeros_like(raw), where=norm > 0)
        np.testing.assert_allclose(got.toarray() @ got.toarray().T, x @ x.T, atol=1e-5)


def test_sparse_topk_equals_brute_force() -> None:
    n = 300
    src, dst = _graph(n)
    _, coupling = citation_profiles(n, src, dst)
    i, j, s = sparse_topk(coupling, k=5, budget=2_000)
    dense = (coupling @ coupling.T).toarray()
    np.fill_diagonal(dense, 0)
    for r in range(n):
        got = np.sort(s[i == r])[::-1]
        nz = np.sort(dense[r][dense[r] > 0])[::-1][:5]
        np.testing.assert_allclose(got, nz, atol=1e-5)
    assert not np.any(i == j)


@pytest.mark.parametrize("use_gpu", [False, True])
def test_dense_topk_equals_brute_force(use_gpu: bool) -> None:
    v = rng.normal(size=(200, 16)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    i, j, s = dense_topk(v, k=4, chunk=33, use_gpu=use_gpu)
    full = v @ v.T
    np.fill_diagonal(full, -np.inf)
    want = np.sort(full, axis=1)[:, ::-1][:, :4]
    got = np.sort(s.reshape(200, 4), axis=1)[:, ::-1]
    # GPU path computes in float16; CPU path in float32.
    np.testing.assert_allclose(got, want, atol=5e-3)
    assert not np.any(i == j)


def test_candidate_pairs_union_and_exact_embedding_scores() -> None:
    v = np.eye(4, dtype=np.float32)
    v[1] = v[0]
    lists = {
        "cocite": (np.array([0], np.int32), np.array([1], np.int32), np.array([0.5], np.float32)),
        "coupling": (np.array([0], np.int32), np.array([2], np.int32), np.array([0.7], np.float32)),
        "emb": (np.array([0], np.int32), np.array([1], np.int32), np.array([1.0], np.float32)),
    }
    p = candidate_pairs(4, lists, emb_scorer(v))
    assert list(zip(p.i.tolist(), p.j.tolist(), strict=True)) == [(0, 1), (0, 2)]
    np.testing.assert_allclose(p.x, [[0.5, 0, 1.0], [0, 0.7, 0.0]])


def test_logistic_learns_the_informative_signal() -> None:
    x = rng.random((4_000, 3)).astype(np.float32)
    y = x[:, 1] + 0.05 * rng.normal(size=4_000) > 0.8
    b = fit_logistic(x, y)
    assert b.w[1] > 5 * max(abs(b.w[0]), abs(b.w[2]))


def test_ranking_metrics_known_values() -> None:
    p = Pairs(
        np.array([0, 0, 0, 1], np.int32),
        np.array([5, 6, 7, 8], np.int32),
        np.zeros((4, 3), np.float32),
    )
    scores = np.array([3.0, 2.0, 1.0, 1.0])
    m = ranking_metrics(p, scores, {(0, 6), (2, 9)}, k=20)
    # query 0: hit at rank 2 -> AP 0.5, nDCG 1/log2(3); query 2 never a candidate -> 0.
    assert m["queries"] == 2
    assert abs(m["map"] - 0.25) < 1e-12
    assert abs(m["ndcg@20"] - (1 / np.log2(3)) / 2) < 1e-12


def test_holdout_splits_citers_and_hides_edges() -> None:
    src, dst = _graph(300)
    keep, fit, test = holdout_edges(src, dst, 40)
    assert (~keep).sum() == len(fit) + len(test) == 80
    assert not ({a for a, _ in fit} & {a for a, _ in test})
    hidden = set(zip(src[~keep].tolist(), dst[~keep].tolist(), strict=True))
    assert hidden == fit | test


def test_select_similar_caps_per_paper_and_packs_buckets() -> None:
    n_pairs = 60
    i = np.repeat(np.arange(2, dtype=np.int32), 30)
    j = np.tile(np.arange(30, dtype=np.int32), 2) + 10
    x = rng.random((n_pairs, 3)).astype(np.float32)
    x[0, 0] = 0
    top = select_similar([Pairs(i, j, x)], Blend((1, 1, 1), 0), k=20)
    si, score, comp = top.i, top.score, top.components
    assert np.bincount(si).tolist() == [20, 20]
    assert score.dtype == np.uint8 and comp.max() < 64
    assert np.all(bucket2(np.array([0, 0.1, 0.5, 0.9], np.float32), (0.3, 0.6)) == [0, 1, 2, 3])


def test_compute_similar_beats_chance_on_a_clustered_graph() -> None:
    # Two communities that cite inside themselves; embeddings agree with the communities.
    n = 400
    comm = np.arange(n) % 2
    s = rng.integers(0, n, 8_000)
    d = rng.integers(0, n, 8_000)
    ok = (comm[s] == comm[d]) & (s != d)
    key = np.unique(s[ok] * n + d[ok])
    src, dst = key // n, key % n
    v = rng.normal(size=(n, 8)).astype(np.float32) + 3 * comm[:, None]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    r = compute_similar(n, src, dst, v, n_holdout=50)
    assert len(r.i) == len(r.j) == len(r.score) == len(r.components)
    assert not np.any(r.i == r.j)
    assert (comm[r.i] == comm[r.j]).mean() > 0.9
    assert r.report["blend"]["map"] > 0


def test_similar_papers_do_not_depend_on_the_block_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 300
    src, dst = _graph(n)
    v = rng.normal(size=(n, 16)).astype(np.float32)
    v = (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float16)
    whole = compute_similar(n, src, dst, v, n_holdout=40)
    monkeypatch.setattr(similar, "PAPER_BLOCK", 37)
    blocked = compute_similar(n, src, dst, v, n_holdout=40)
    for field in ("i", "j", "score", "components"):
        assert np.array_equal(getattr(whole, field), getattr(blocked, field)), field
    assert whole.report == blocked.report


def test_sparse_topk_of_some_rows_is_a_slice_of_all_rows() -> None:
    cocite, _ = citation_profiles(300, *_graph(300))
    rows = np.array([3, 4, 250])
    i, j, s = sparse_topk(cocite, k=5)
    some = sparse_topk(cocite, k=5, rows=rows, budget=1)
    keep = np.isin(i, rows)
    for a, b in zip((i[keep], j[keep], s[keep]), some, strict=True):
        assert np.array_equal(a, b)
