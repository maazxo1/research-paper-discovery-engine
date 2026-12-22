# Spike 03: D1 FTS5 for the delta segment

- **Date:** 2026-12-22 · **Status:** Done (local workerd and remote D1 Free, region EEUR). Two design changes made: **ADR-022**.
- **Question:** Does D1 Free support what the delta segment needs ([04](../04-storage-and-index-format.md) §13): an external-content FTS5 table with porter stemming, diacritic folding and column-weighted `bm25()`, within the free row budgets?
- **Code:** [`apps/worker/migrations/`](../../apps/worker/migrations/), [`apps/worker/test/worker.test.ts`](../../apps/worker/test/worker.test.ts) (suite "D1 FTS5 delta segment"). Run with `pnpm --filter @rpde/worker test`.

## Functional results
| Check | Local (workerd) | Remote D1 |
|---|---|---|
| Migration applies (`fts5(…, content='delta_papers', tokenize='porter unicode61 remove_diacritics 2')`) | ✅ | ✅ |
| Any MATCH query with 0001 schema | ✅ (wrongly) | ❌ `no such column: T.authors` |
| Any MATCH query after migration 0002 | ✅ | ✅ |
| `bm25(delta_fts, 3.0, 1.0, 0.5)`: title match outranks abstract-only match | ✅ | ✅ |
| Porter stemming (`network` matches "networks") | ✅ | n/a |
| `remove_diacritics 2` (`authors:gomez` matches "Gómez") | ✅ | ✅ (100/100) |
| Paper row + FTS row in one atomic `batch()` | ✅ | ✅ |
| `CHECK (source IN ('arxiv','openalex'))` | ✅ | n/a |

## Measurements (remote, 100 synthetic papers, ~1.2 KB abstracts)
| Metric | Value |
|---|---|
| Rows written per paper (paper row + partial index + FTS row) | **3** (300 for 100) |
| FTS5 shadow-table writes counted separately | No |
| Batch of 200 statements, SQL duration | 13.9 ms |
| `MATCH 'graph AND retrieval'` + bm25 ORDER BY, LIMIT 10 | 0.39 ms SQL, **198 rows read** (~99 matches) |
| Health check from the deployed Worker, first request | 202 ms D1 round trip (cold, cross-region) |

## Findings
1. ❌→✅ **External-content FTS5 columns must exist by name in the content table.** Remote D1 rejected every MATCH because `delta_papers` had `authors_json` but not `authors`. Local workerd only fails when it actually reads the column, so the local tests passed. **Fix:** migration `0002_fts_authors_column.sql`, plus two regression tests: a schema invariant (every FTS column exists in the content table) and a `highlight()` test. Both fail without the fix.
2. ✅ **Writes are cheap:** 3 rows per paper. At ~1.5k papers/day that is ~4.5k of the 100k/day limit.
3. ⚠️ **Reads are the real constraint.** D1 counts every row a query touches, about 2 per matching paper for FTS5. The planned per-query scan of ~10k delta vector rows would have capped the engine at ~500 searches/day (5M rows/day). **Fix (ADR-022):** packed vectors in `delta_vec_pack` (1–2 rows per search), a match guard using base-index statistics, edge caching of delta results, and `rows_read` metering. Target ≤ 60 rows per search on average. Spec: [06](../06-search-ranking.md) §3.3, [04](../04-storage-and-index-format.md) §13.
4. Rule kept: external-content tables do not sync themselves. Ingest writes `delta_papers` and `delta_fts` in the same `batch()`, and compaction uses the FTS5 `'delete'` command or `'rebuild'`.

## Follow-ups
- Phase 1: implement `delta_vec_pack` with migration 0003 and measure rows read per search on real arXiv data.
- Delete the 100 synthetic spike rows before real ingest starts.
