-- 0002: external-content FTS5 columns must exist by name in the content table.
-- delta_fts(title, abstract, authors) reads delta_papers.authors, which 0001 lacked
-- (only authors_json). Remote D1 rejects every MATCH with "no such column: T.authors".
-- Found by Phase-0 spike 03 (docs/spikes/spike-03-d1-fts5.md).

-- Space-joined author display names, written by ingest alongside authors_json.
ALTER TABLE delta_papers ADD COLUMN authors TEXT NOT NULL DEFAULT '';

-- Re-derive the index from the content table so both agree.
INSERT INTO delta_fts (delta_fts) VALUES ('rebuild');
