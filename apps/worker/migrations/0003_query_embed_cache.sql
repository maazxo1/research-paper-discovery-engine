-- 0003: query-embedding cache (ADR-028). The Cache API is a no-op on *.workers.dev, so
-- embeddings of recent queries are kept here: f16 vectors (2 KB), 2-day TTL. One row read per
-- cache lookup, one row written per miss (rows read/written are the D1 Free budgets).
CREATE TABLE query_embed_cache (
  key     TEXT PRIMARY KEY,          -- hex sha-256 of model + "\n" + normalised query (128 bits)
  vec     BLOB NOT NULL,             -- f16 little-endian, dim values
  created INTEGER NOT NULL           -- unix seconds
) WITHOUT ROWID;
CREATE INDEX ix_query_embed_created ON query_embed_cache(created);
