-- 0004: delta segment counters (ADR-022 match guard). count(*) over delta_papers would read
-- every row; the ingest keeps n_papers here in the same batch as its inserts and deletes, so
-- a search reads one row (and caches it per isolate).
CREATE TABLE delta_stats (
  k TEXT PRIMARY KEY,
  v INTEGER NOT NULL
) WITHOUT ROWID;
INSERT INTO delta_stats (k, v) SELECT 'n_papers', count(*) FROM delta_papers;
