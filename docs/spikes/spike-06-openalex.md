# Spike 06: Reading OpenAlex on free compute

- **Date:** 2026-12-22 · **Status:** Done. Selection method changed: **ADR-024**.
- **Question:** Can the developer PC select and download ~1M CS papers from OpenAlex at $0, in reasonable time?
- **Code:** [`pipeline/spikes/spike06_openalex_columns.py`](../../pipeline/spikes/spike06_openalex_columns.py) (bytes per column from Parquet footers only), [`pipeline/spikes/spike06_openalex_scan.py`](../../pipeline/spikes/spike06_openalex_scan.py) (real scan throughput). Run with `uv run python spikes/<file>` in `pipeline/`.

## Snapshot facts (manifest, 2026-12-22)
- Works: **1,898 Parquet files, 744 GB, ~465M works**, at `s3://openalex/data/parquet/works/updated_date=*/` (anonymous HTTPS works). A JSON Lines copy also exists under `data/jsonl/`.
- The path in the old design SQL (`data/works/`) no longer exists.

## Bytes per column (footer metadata of 24 spread files, extrapolated)
| Column | Share | ≈ GB |
|---|---|---|
| abstract_inverted_index | 29.0% | 216 |
| authorships | 15.0% | 111 |
| keywords, concepts, locations, primary_location | 29.6% | 220 |
| referenced_works | 4.7% | 35 |
| title | 3.3% | 25 |
| id + year + type + language + cited_by_count + is_retracted + primary_topic | ~1.5% | **~11** |

## Measurements
| Test | Result |
|---|---|
| Selection columns over the 3 largest files (1.2M rows, 3.19 GB files) | **2.1 s, 572k rows/s**, 28 MB read (13.3 MB/s) |
| Extrapolated selection pass over all 465M works | **~11 GB, ~15 min** |
| CS share (field 17) in recent partitions | 10.6% |
| API: `filter=primary_topic.field.id:17,has_abstract:true,publication_year:2015-2026,cited_by_count:>4` | **1.59M works**; 200 per page, 2.8 MB/page (~14 KB/work), 2.8 s/page |
| API budget headers (no key) | `X-RateLimit-Limit: 1000`, `X-RateLimit-Limit-USD: 0.1`, cost $0.0001 per list request, prepaid $0 |

## Findings
1. ✅ **Selecting the corpus from S3 is cheap** when only light columns are read: ~11 GB and ~15 min for the whole snapshot.
2. ❌ **Reading the heavy columns from S3 is not.** Selected papers are spread over every file and row group, so fetching their abstracts, authors and references would download most of ~390 GB (9–17 h on a home connection, and the disk to hold it).
3. ✅ **The API is the right tool for full records.** ~8k requests fetch all 1.59M candidates. With a free OpenAlex key ($1/day ≈ 10k list requests) that is one day; without a key ($0.10/day ≈ 1k) about 8 days. There is no payment method, so the limit fails closed.
4. **Decision (ADR-024):** step A selects ids from S3 light columns; step B fetches full records through the API. [05](../05-data-pipeline.md) §1–2 updated.
5. 📌 The filter already yields 1.59M papers with abstracts and ≥ 5 citations since 2015, comfortably above the ~1M target, so the stratified cut has room to choose.
