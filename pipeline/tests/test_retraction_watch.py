from pathlib import Path

import pyarrow as pa

from rpde_pipeline.sources.retraction_watch import mark, retracted_dois

ROWS = """OriginalPaperDOI,RetractionNature,RetractionDate
10.1/A,Retraction,7/16/2026 0:00
10.1/b,Expression of concern,7/16/2026 0:00
10.1/c,Retraction,1/5/2020 0:00
10.1/c,Reinstatement,2/5/2021 0:00
10.1/d,Reinstatement,2/5/2021 0:00
10.1/d,Retraction,3/5/2022 0:00
unavailable,Retraction,3/5/2022 0:00
"""


def test_only_standing_retractions_count(tmp_path: Path) -> None:
    (tmp_path / "rw.csv").write_text(ROWS, encoding="utf-8")
    assert retracted_dois(tmp_path / "rw.csv") == {"10.1/a", "10.1/d"}


def test_mark_adds_to_what_openalex_says() -> None:
    t = pa.table({"doi": ["10.1/a", "", "10.1/x"], "is_retracted": [False, False, True]})
    assert mark(t, {"10.1/a"})["is_retracted"].to_pylist() == [True, False, True]
