"""Build CitCtx-RPDE for a corpus profile (plan step 3.6): `rpde {sample,full} citctx`.

Writes `{out}/citctx/{train,dev,test}.jsonl` and `card.json` (source, licence, counts,
leakage control). See `sources/unarxive.py` for how queries and grades are made.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from rpde_pipeline.config import DATA
from rpde_pipeline.corpus import read_corpus
from rpde_pipeline.sources import unarxive

log = logging.getLogger(__name__)

RAW = DATA / "raw" / "unarxive"
SIZES = {"train": 50_000, "dev": 2_000, "test": 2_000}


def build(out: Path, raw: Path = RAW) -> Path:
    papers = read_corpus(out / "corpus.parquet")
    in_corpus = {p.openalex_id for p in papers if p.openalex_id}
    paras = unarxive.paragraph_splits(raw)
    drop = unarxive.leaked(paras)
    log.info(
        "paragraphs per split %s; %d in more than one split (dropped)",
        {k: len(v) for k, v in paras.items()},
        len(drop),
    )
    card: dict[str, object] = {
        "name": "CitCtx-RPDE",
        "source": "saier/unarXive_citrec (Hugging Face), CC BY-SA 4.0",
        "corpus_papers_with_openalex_id": len(in_corpus),
        "leaked_paragraphs_dropped": len(drop),
        "grades": {"3": "cited by this sentence", "1": "co-cited in the same paragraph"},
        "splits": {},
    }
    dest = out / "citctx"
    for split, name in unarxive.SPLITS.items():
        qs = unarxive.build_queries(unarxive.read_instances(raw / name), split, in_corpus, drop)
        chosen = unarxive.sample_queries(qs, SIZES[split])
        unarxive.write_queries(chosen, dest / f"{split}.jsonl")
        card["splits"][split] = {  # type: ignore[index]
            "candidates": len(qs),
            "queries": len(chosen),
            "mean_grade3_targets": sum(sum(1 for g in q.grades.values() if g == 3) for q in chosen)
            / max(1, len(chosen)),
        }
        log.info("%s: %d candidate queries, kept %d", split, len(qs), len(chosen))
    (dest / "card.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    return dest
