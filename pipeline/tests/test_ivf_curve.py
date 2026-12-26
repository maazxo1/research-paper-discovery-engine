"""The recall curve must score codes and count kept papers as the search itself does."""

import numpy as np

from rpde_pipeline.eval.ivf_curve import code_table, found_by_probes
from rpde_pipeline.vectors import code_scores, sign_codes


def test_code_table_scores_match_the_search() -> None:
    rng = np.random.default_rng(3)
    q = rng.normal(size=64).astype(np.float32)
    codes = sign_codes(rng.normal(size=(50, 64)).astype(np.float32))
    got = code_table(q)[np.arange(8), codes].sum(axis=1)
    np.testing.assert_allclose(got, code_scores(codes, q))


def test_found_by_probes_only_counts_opened_clusters() -> None:
    docs = np.arange(20)
    ranks = np.repeat([0, 1], 10)
    exact = np.array([0, 1, 2, 3, 4, 10, 11, 12, 13, 14])
    got = found_by_probes(ranks, np.ones(20), docs, exact, (1, 2))
    assert got == [(0.5, 0.5), (1.0, 1.0)]
