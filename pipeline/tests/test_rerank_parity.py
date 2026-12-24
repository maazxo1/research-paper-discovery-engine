from __future__ import annotations

import numpy as np

from rpde_pipeline.eval import rerank_parity as rp


def test_text_matches_what_the_browser_sends() -> None:
    assert rp.rerank_text("T", "") == "T"
    long = "word " * 100
    t = rp.rerank_text("Title", long)
    assert t.startswith("Title. word")
    assert len(t) <= len("Title. ") + rp.SNIPPET
    assert rp.clip("abc defgh", 6) == "abc de"  # no space in the back half: hard cut


def test_compare_passes_on_matching_scores_and_fails_on_a_swap() -> None:
    rng = np.random.default_rng(0)
    x = [rng.random(25), rng.random(25)]
    near = [v + rng.normal(0, 1e-5, 25) for v in x]
    ok = rp.compare(x, near)
    assert ok.passed and ok.top5_agree == 2 and ok.max_abs_diff < 1e-4
    swapped = [x[0].copy(), x[1].copy()]
    best, worst = int(np.argmax(x[0])), int(np.argmin(x[0]))
    swapped[0][[best, worst]] = swapped[0][[worst, best]]
    bad = rp.compare(x, swapped)
    assert not bad.passed and bad.top5_agree == 1


def test_a_rescaled_score_fails_even_with_the_same_order() -> None:
    # The blend z-scores the scores, but the offline rows reuse GPU scores as if they were
    # Workers AI's: the values themselves must agree, not only their order.
    x = [np.linspace(0, 1, 25)]
    assert not rp.compare(x, [0.5 * x[0]]).passed


def test_saturated_near_ties_do_not_fail_the_check() -> None:
    # The CitCtx query "2) SYNTHIA to Cityscapes": 2 weak matches, then 23 scores at the
    # sigmoid floor; differences of 1e-7 reorder the tail and pull Spearman to ~0.9.
    rng = np.random.default_rng(1)
    x = np.concatenate([[0.011326, 0.011225, 0.000254], np.full(22, 3.7e-5)])
    y = x + rng.normal(0, 1e-7, 25)
    y[:2] += [6e-6, -2.4e-5]
    p = rp.compare([x], [y])
    assert p.rho_min < 0.99  # the old rule would have failed
    assert p.passed


def test_same_top_treats_scores_within_tolerance_as_ties() -> None:
    x = np.array([0.9, 0.5, 0.5004, 0.1, 0.0])
    y = np.array([0.9, 0.5004, 0.5, 0.1, 0.0])
    assert rp.same_top(x, y, k=3)
    assert not rp.same_top(x, np.array([0.1, 0.5, 0.5, 0.9, 0.0]), k=3)


def test_workers_ai_scores_are_put_back_in_input_order() -> None:
    def post(body: dict[str, object]) -> dict[str, object]:
        n = len(body["contexts"])  # type: ignore[arg-type]
        rows = [{"id": i, "score": float(i)} for i in reversed(range(n))]
        return {"out": {"response": rows, "usage": {"neurons": 0.5}}}

    scores, neurons = rp.workers_ai_scores([("q", ["a", "b", "c"])], "unused", post)
    assert scores[0].tolist() == [0.0, 1.0, 2.0]
    assert neurons == 0.5
