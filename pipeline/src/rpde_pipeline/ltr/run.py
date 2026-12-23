"""`rpde {sample,full} ltr train`: fit, evaluate on CitCtx-test, ablate, export."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from rpde_pipeline.config import AS_OF_YEAR
from rpde_pipeline.eval.metrics import randomization_test
from rpde_pipeline.ltr import export, train

log = logging.getLogger(__name__)


def train_and_export(out: Path, ablate: bool = True) -> dict[str, Any]:
    ltr = out / "ltr"
    features, monotone = train.feature_spec()
    splits = {s: train.load_split(ltr, s, features) for s in ("train", "dev", "test")}
    for name, s in splits.items():
        dumped = json.loads((ltr / f"{name}.dump.json").read_text(encoding="utf-8"))
        if dumped["as_of_year"] != AS_OF_YEAR:
            raise RuntimeError(f"{name} was dumped as of {dumped['as_of_year']}, not {AS_OF_YEAR}")
        log.info("%s: %d queries, %d rows", name, len(s.sizes), len(s.y))
    tr, dev, test = splits["train"], splits["dev"], splits["test"]
    model = train.fit(tr, dev, features, monotone)
    rrf = train.ndcg_per_query(train.pool_order_scores(test), test)
    ltr_nd = train.ndcg_per_query(train.predict(model, test, features), test)
    p_value = randomization_test(ltr_nd, rrf)
    report: dict[str, Any] = {
        "queries": {k: len(s.sizes) for k, s in splits.items()},
        "best_iteration": model.best_iteration,
        "test_ndcg10": {"rrf": float(rrf.mean()), "ltr": float(ltr_nd.mean()), "p": p_value},
        "gain_share": train.gain_by_group(model),
    }
    if ablate:
        report["drop_group"] = train.drop_group_ablation(tr, dev, test, features, monotone, ltr_nd)
    rng = np.random.default_rng(3)
    sample = dev.x[rng.choice(len(dev.y), size=min(10_000, len(dev.y)), replace=False)]
    meta = export.export(
        model,
        features,
        AS_OF_YEAR,
        sample,
        ltr / "model",
        {"trained_on": "CitCtx-RPDE train, early stopping on dev", "test": report["test_ndcg10"]},
    )
    report["model_version"] = meta["model_version"]
    (ltr / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report
