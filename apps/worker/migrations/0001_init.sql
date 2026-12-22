-- 0001_init: delta segment + user data. Spec: docs/04-storage-and-index-format.md §13.

-- ===== delta segment (papers since the last compaction) =====
CREATE TABLE delta_papers (
  id                INTEGER PRIMARY KEY,           -- provisional doc id: 2^31 + seq
  openalex_id       INTEGER,
  doi               TEXT,
  arxiv_id          TEXT,
  title             TEXT NOT NULL,
  abstract          TEXT,
  authors_json      TEXT NOT NULL,
  venue_name        TEXT,
  year              INTEGER,
  pub_date          TEXT,
  field             INTEGER,
  subfield          INTEGER,
  flags             INTEGER NOT NULL DEFAULT 0,
  refs_json         TEXT,
  vec_bin           BLOB,
  vec_i8            BLOB,
  embed_model       TEXT,
  source            TEXT NOT NULL CHECK (source IN ('arxiv', 'openalex')),
  source_updated_at TEXT NOT NULL,
  ingested_at       TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE UNIQUE INDEX ux_delta_doi   ON delta_papers(doi)      WHERE doi IS NOT NULL;
CREATE UNIQUE INDEX ux_delta_arxiv ON delta_papers(arxiv_id) WHERE arxiv_id IS NOT NULL;
CREATE INDEX ix_delta_embed ON delta_papers(id) WHERE vec_bin IS NULL;

-- External-content FTS5; kept in sync explicitly by the ingest code (same batch).
CREATE VIRTUAL TABLE delta_fts USING fts5(
  title, abstract, authors,
  content = 'delta_papers', content_rowid = 'id',
  tokenize = 'porter unicode61 remove_diacritics 2'
);

CREATE TABLE ingest_state (
  source     TEXT PRIMARY KEY,
  watermark  TEXT NOT NULL,
  cursor     TEXT,
  updated_at TEXT NOT NULL
);
CREATE TABLE retractions (
  doi         TEXT PRIMARY KEY,
  kind        TEXT NOT NULL,
  notice_date TEXT,
  updated_at  TEXT NOT NULL
);
CREATE TABLE compaction_log (
  index_version INTEGER PRIMARY KEY,
  max_delta_id  INTEGER NOT NULL,
  deployed_at   TEXT NOT NULL
);

-- ===== users =====
CREATE TABLE users (
  id           TEXT PRIMARY KEY,
  github_id    INTEGER UNIQUE NOT NULL,
  login        TEXT NOT NULL,
  display_name TEXT,
  role         TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
  created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE sessions (
  id_hash    TEXT PRIMARY KEY,
  user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  expires_at TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX ix_sessions_user ON sessions(user_id);
CREATE TABLE libraries (
  id         TEXT PRIMARY KEY,
  user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  name       TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 100),
  is_public  INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE library_items (
  library_id TEXT NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
  paper_key  TEXT NOT NULL,
  note       TEXT CHECK (note IS NULL OR length(note) <= 2000),
  added_at   TEXT NOT NULL DEFAULT (datetime('now')),
  PRIMARY KEY (library_id, paper_key)
) WITHOUT ROWID;
CREATE TABLE saved_searches (
  id           TEXT PRIMARY KEY,
  user_id      TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  query        TEXT NOT NULL,
  filters_json TEXT,
  feed_token   TEXT UNIQUE NOT NULL,
  created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE deep_runs (
  id          TEXT PRIMARY KEY,
  user_id     TEXT,
  mode        TEXT NOT NULL CHECK (mode IN ('deep', 'ask')),
  question    TEXT NOT NULL,
  status      TEXT NOT NULL,
  result_json TEXT,
  created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
