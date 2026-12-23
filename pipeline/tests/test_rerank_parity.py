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


def test_compare_passes_only_on_matching_orders() -> None:
    x = [np.arange(25.0), np.arange(25.0)[::-1]]
    same = rp.compare(x, [2 * v + 1 for v in x])  # monotone: order equal
    assert same.passed and same.rho_min == 1.0 and same.top5_identical == 2
    swapped = [x[0].copy(), x[1].copy()]
    swapped[0][[24, 0]] = swapped[0][[0, 24]]
    assert not rp.compare(x, swapped).passed


def test_workers_ai_scores_are_put_back_in_input_order() -> None:
    def post(body: dict[str, object]) -> dict[str, object]:
        n = len(body["contexts"])  # type: ignore[arg-type]
        rows = [{"id": i, "score": float(i)} for i in reversed(range(n))]
        return {"out": {"response": rows, "usage": {"neurons": 0.5}}}

    scores, neurons = rp.workers_ai_scores([("q", ["a", "b", "c"])], "unused", post)
    assert scores[0].tolist() == [0.0, 1.0, 2.0]
    assert neurons == 0.5
