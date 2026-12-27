"""Model export (plan step 3.7): the LightGBM dump plus parity vectors.

`model.json` holds `dump_model(num_iteration=best)`: the dump does not record early
stopping, so the best iteration is passed explicitly (otherwise every trained tree would be
exported). The index builder converts it with `fromLightGbmDump` and refuses to ship it
unless the TypeScript scores match LightGBM's on the parity vectors (|Δ| < 1e-6).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.ltr.train import Trained

PARITY_TOL = 1e-6


def split_thresholds(dump: dict[str, Any]) -> list[tuple[int, float]]:
    """(feature, threshold) of every split node in the dump."""
    out: list[tuple[int, float]] = []
    stack = [t["tree_structure"] for t in dump["tree_info"]]
    while stack:
        n = stack.pop()
        if "split_feature" in n:
            out.append((int(n["split_feature"]), float(n["threshold"])))
            stack += [n["left_child"], n["right_child"]]
    return out


def parity_inputs(
    sample: np.ndarray, dump: dict[str, Any], rng: np.random.Generator, n_edge: int = 2000
) -> np.ndarray:
    """Real rows plus the edge cases where a port goes wrong: values exactly at a threshold
    and one ulp either side, NaN, and zero."""
    f = sample.shape[1]
    base = sample[rng.integers(0, len(sample), n_edge)].copy()
    th = split_thresholds(dump)
    rows = [sample]
    if th:
        pick = rng.integers(0, len(th), n_edge)
        for k, how in enumerate(("at", "below", "above")):
            b = base.copy()
            for r, i in enumerate(pick.tolist()):
                feat, t = th[i]
                b[r, feat] = (
                    t if how == "at" else np.nextafter(t, -np.inf if how == "below" else np.inf)
                )
            rows.append(b[k::3])
    nan = base[: n_edge // 4].copy()
    nan[rng.random(nan.shape) < 0.3] = np.nan
    zero = base[: n_edge // 8].copy()
    zero[rng.random(zero.shape) < 0.3] = 0.0
    rows += [nan, zero, np.full((1, f), np.nan), np.zeros((1, f))]
    return np.concatenate(rows)


def model_version(dump: dict[str, Any]) -> str:
    raw = json.dumps(dump, sort_keys=True, separators=(",", ":")).encode()
    return "ltr-" + hashlib.sha256(raw).hexdigest()[:12]


def export(
    t: Trained,
    features: Sequence[str],
    as_of_year: int,
    parity_sample: np.ndarray,
    dest: Path,
    extra_meta: dict[str, Any] | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Writes model.json, parity.X.f8.npy and parity.y.f8.npy into `dest`."""
    if list(t.features) != list(features):
        raise ValueError("export expects a model over every feature, in features.json order")
    dump: dict[str, Any] = t.booster.dump_model(num_iteration=t.best_iteration)
    if len(dump["tree_info"]) != t.best_iteration:
        raise RuntimeError("dump_model did not stop at the best iteration")
    meta = {
        "model_version": model_version(dump),
        "features": list(features),
        "as_of_year": as_of_year,
        "best_iteration": t.best_iteration,
        "params": t.params,
        **(extra_meta or {}),
    }
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "model.json").write_text(json.dumps({"meta": meta, "dump": dump}), encoding="utf-8")
    x = parity_inputs(parity_sample, dump, np.random.default_rng(seed))
    y = np.asarray(t.booster.predict(x, raw_score=True, num_iteration=t.best_iteration))
    np.save(dest / "parity.X.f8.npy", x.astype(np.float64))
    np.save(dest / "parity.y.f8.npy", y.astype(np.float64).reshape(-1, 1))
    return meta
