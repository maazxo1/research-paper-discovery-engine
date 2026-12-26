-- Daily new papers (ADR-040). The delta tables are empty until the first ingest, so columns can
-- be replaced without moving data.
-- Vectors are kept as base64 text: D1 returns BLOBs as JSON arrays of numbers, which costs a
-- Worker several times more CPU to read than a string, and the weekly merge reads JSON anyway.
DROP INDEX ix_delta_embed;
ALTER TABLE delta_papers DROP COLUMN vec_bin;
ALTER TABLE delta_papers DROP COLUMN vec_i8;
ALTER TABLE delta_papers ADD COLUMN vec TEXT; -- base64 float16 LE, 1,024 values; NULL = to embed
CREATE INDEX ix_delta_embed ON delta_papers(id) WHERE vec IS NULL;

-- Sign codes of the embedded papers, for the search-time scan. One row per 1,024 provisional
-- ids. `recs` is a run of 176-character records: base64 of u32 LE (id - 2^31) + 128 code
-- bytes. 132 bytes need no base64 padding, so appending a record is string concatenation.
CREATE TABLE delta_vec_pack (
  chunk INTEGER PRIMARY KEY,
  n     INTEGER NOT NULL,
  model TEXT NOT NULL,
  recs  TEXT NOT NULL
);

-- Next provisional id offset. Never reset, so an id is not reused after a weekly merge.
INSERT INTO delta_stats (k, v) VALUES ('next_seq', 1);
