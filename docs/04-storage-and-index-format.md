# 04 — Storage Design and Index Format Specification

> Normative specification for every persisted structure. The key words **MUST**, **SHOULD** and **MAY** follow RFC 2119. Format changes require a `format_version` bump and an ADR ([11](11-decision-log.md)).

## 1. Logical data model

```mermaid
erDiagram
  PAPER ||--o{ AUTHORSHIP : has
  AUTHOR ||--o{ AUTHORSHIP : writes
  PAPER }o--o| VENUE : "published in"
  PAPER ||--o{ PAPER_TOPIC : "classified as"
  TOPIC }o--|| SUBFIELD : ""
  SUBFIELD }o--|| FIELD : ""
  PAPER ||--o{ CITATION : "cites"
  PAPER ||--o{ CITATION : "cited by"
  PAPER ||--o{ SIMILAR : "similar to"
  PAPER ||--o{ EXTERNAL_ID : "doi / arxiv / openalex"
  USER ||--o{ LIBRARY : owns
  LIBRARY ||--o{ LIBRARY_ITEM : contains
  LIBRARY_ITEM }o--|| PAPER : ""
  USER ||--o{ SAVED_SEARCH : ""
```

### 1.1 Logical → physical mapping
| Logical entity | Base segment (immutable, static assets) | Delta / mutable (D1, DO) |
|---|---|---|
| PAPER text + metadata | Doc store (§5) | `delta_papers` |
| PAPER attributes and metrics | Columnar store (§6) | `delta_papers` columns |
| PAPER text index | Inverted index (§7) | `delta_fts` (FTS5) |
| PAPER embedding | IVF index (§8) | `delta_papers.vec_bin`, `vec_i8` |
| CITATION | CSR graph (§9) | `delta_papers.refs_json` |
| SIMILAR | Graph block `sim` section (§9) | — (computed at compaction) |
| EXTERNAL_ID | ID map (§10) | `delta_papers.doi`, `arxiv_id`, `openalex_id` |
| AUTHOR, VENUE, TOPIC | Entity blocks (§11) | — |
| USER, LIBRARY, SAVED_SEARCH | — | D1 (§13) |
| Budgets, events, deep runs | — | Durable Objects (§14), D1 |

## 2. Segment layout and file budget (v1 target ≈ 1M papers)

```
/idx/manifest.json
/idx/v{N}/docs/b{blk:05}.bin           doc store blocks (512 docs)           ~1,954 files  ~750 MB
/idx/v{N}/cols/{col}/c{chunk:03}.bin   column chunks (65,536 docs)           ~176 files    ~14 MB
/idx/v{N}/lex/root.bin                 dictionary root                       1
/idx/v{N}/lex/d{blk:05}.bin            dictionary blocks (4,096 terms)       ~730          ~45 MB
/idx/v{N}/lex/p{pack:05}.bin           postings packs (~96 KB)               ~3,700        ~350 MB
/idx/v{N}/lex/l{pack:03}.bin           pruned long lists (~2 MB)             ~40           ~70 MB
/idx/v{N}/vec/proj.bin                 projection (PCA/MRL) params           1             ~1 MB
/idx/v{N}/vec/centroids.bin            IVF centroids                         1             ~2 MB
/idx/v{N}/vec/k{cluster:04}.bin        IVF cluster files                     4,096         ~400 MB
/idx/v{N}/graph/g{blk:05}.bin          out + in + sim for 512 nodes          ~1,954        ~200 MB
/idx/v{N}/idmap/{hh}.bin               external-id → doc id (256 buckets)    256           ~40 MB
/idx/v{N}/suggest/{prefix}.bin         autocomplete partitions               ~1,000        ~20 MB
/idx/v{N}/ent/a{blk:04}.bin            author blocks (1,024 authors)         ~1,500        ~60 MB
/idx/v{N}/ent/t{blk:02}.bin, venues    topic/venue blocks                    ~20           ~2 MB
/idx/v{N}/model/ltr.bin                GBDT model (flattened)                1             <1 MB
TOTAL index ≈ 15,400 files, ≈ 1.95 GB  (+ SPA ≈ 60 files)  → headroom ≈ 4,500 files under the 20,000 cap
```
The builder **MUST** fail the build if the total file count exceeds **19,000** or any file exceeds **20 MiB** (safety margins under 20,000 and 25 MiB).

## 3. Conventions
- Byte order: **little-endian**. Types: `u8, u16, u32, u64, i8, f16, f32`.
- `varint`: unsigned LEB128. `svarint`: zigzag + LEB128.
- **Bit-packed blocks (BP128):** integers in groups of 128, each group prefixed with a `u8` bit width `b`, then `ceil(128·b/8)` bytes. The final partial group is varint-encoded.
- **Delta coding:** sorted ID lists store `id[0]` and then the gaps `id[i]−id[i−1]`.
- Strings: UTF-8, length-prefixed with `varint`. Text is NFC-normalised.
- Compression: payloads **MAY** be gzip (`flags.bit0`). Readers use the native `DecompressionStream`.
- Checksum: xxHash32 (seed 0) of the uncompressed payload.

### 3.1 Common file header (32 bytes, every `.bin`)
| Offset | Type | Field |
|---|---|---|
| 0 | u8[4] | magic `"RPDE"` |
| 4 | u16 | `kind` (1 doc, 2 col, 3 dictroot, 4 dict, 5 postings, 6 longlist, 7 proj, 8 centroids, 9 cluster, 10 graph, 11 idmap, 12 suggest, 13 entity, 14 model) |
| 6 | u16 | `format_version` (starts at 1) |
| 8 | u32 | `flags` (bit0 gzip payload) |
| 12 | u32 | `item_count` |
| 16 | u32 | `payload_len` (stored bytes) |
| 20 | u32 | `raw_len` (uncompressed bytes) |
| 24 | u32 | `checksum` |
| 28 | u32 | reserved (0) |

Readers **MUST** reject unknown `magic` or a `format_version` greater than they support. They **SHOULD** support `format_version` N and N−1.

## 4. Manifest (`/idx/manifest.json`)
```jsonc
{
  "index_version": 12,                       // monotonically increasing
  "format_version": 1,
  "built_at": "2026-12-27T03:14:00Z",
  "git_sha": "…",
  "corpus": { "n_docs": 1004213, "snapshot": "openalex-2026-11-30", "delta_watermark": "2026-12-27T00:00:00Z" },
  "lexical": { "avgdl_title": 9.8, "avgdl_abstract": 171.3, "k1": 1.2, "b": 0.75,
               "field_weights": { "title": 3.0, "abstract": 1.0 }, "impact_scale": 0.0371,
               "n_terms": 2913344, "prune_threshold_df": 20000, "prune_keep": 20000 },
  "vector": { "model": "@cf/baai/bge-m3", "dim": 1024, "proj_dim": 256, "k": 4096,
              "code_bits": 1024, "nprobe_default": 14 },
  "ltr": { "model_version": "ltr-2026-12-26", "n_trees": 120, "features": ["…"] },
  "files": { "count": 15398, "bytes": 2093113344, "sha256_tree": "…" }
}
```
The manifest is validated by a Zod schema in `@rpde/index-format` and cached per isolate.

## 5. Doc store (`docs/b{blk}.bin`, kind 1)
- Block `blk = doc_id >> 9` holds docs `blk·512 … blk·512+511`.
- Payload: `u32 offsets[item_count+1]`, then the records. **Each record is compressed individually with raw deflate** (header `flags.bit0 = 0`, so the block itself is not gzipped). A reader inflates only the records it needs. Rationale: [Spike 01](spikes/spike-01-cpu.md) measured whole-block gunzip at ~1.5–2 ms per block, against ~0.01 ms per record (ADR-021). Each decompressed record:

| Field | Encoding |
|---|---|
| `openalex_id` | u64 (0 if none) |
| `title` | string |
| `abstract` | string (may be empty) |
| `authors` | varint n, then n × (`author_ent_id` u32, name string), truncated to the first 10 plus a count |
| `n_authors` | varint |
| `venue_name` | string |
| `doi`, `arxiv_id` | string (empty if none) |
| `oa_url` | string |
| `pub_date` | string `YYYY-MM-DD` |

Typical block ≈ 400–450 KB (per-record deflate). Text is stored **once** here. Snippets are computed at query time from the title/abstract of the top-20 only.

## 6. Columnar store (`cols/{col}/c{chunk}.bin`, kind 2)
Chunk `c = doc_id >> 16` (65,536 docs). Payload = a raw typed array, so it is zero-copy into a `TypedArray`.

| Column | Type | Meaning |
|---|---|---|
| `year` | u8 | year − 1900 (0 = unknown) |
| `field` | u8 | OpenAlex field index (dictionary in the manifest) |
| `subfield` | u16 | subfield index |
| `flags` | u8 | bit0 is_oa, bit1 retracted, bit2 has_abstract, bit3 preprint, bit4 survey-like title, bit5 has_fulltext |
| `cites_log` | u8 | round(16·log2(1+cited_by_total)) |
| `velocity` | u8 | round(16·log2(1+cites_last_2y)) |
| `citerank_p` | u8 | CiteRank percentile ×255 |
| `pagerank_p` | u8 | PageRank percentile ×255 |
| `cite_pctl_age` | u8 | citation percentile within (year, field) ×255 |
| `venue_prior` | u8 | quantised venue prior |
| `cluster` | u16 | IVF cluster ID (for "more like this" and diagnostics) |

Filters and LTR features are computed directly from these arrays. Filtering is a predicate evaluated over packed arrays, with no per-document object allocation.

## 7. Inverted index

### 7.1 Tokenisation (package `@rpde/tokenizer`, normative)
1. NFC → lowercase → strip diacritics (NFKD + remove combining marks).
2. Split on Unicode non-alphanumerics. Keep `-` and `.` between alphanumerics as one token (`gpt-4`, `u-net`, `1.5b`), and also emit the parts.
3. Stopword list v1 (fixed, in the package).
4. **Stemming:** Porter2 (English) on unigrams. The raw form is *also* indexed when it contains a digit or is all-caps in the source (acronym preservation: `BERT`, `GAN`, `RAG`).
5. **Bigrams:** adjacent non-stopword stem pairs `"w1 w2"` (one space). They are indexed only if df ≥ 10 at build time.
6. **Fielded terms:** `a:{surname}` for author surnames and `v:{token}` for venue tokens.

The same package version **MUST** be used by the builder, the Worker and the browser. The manifest records `tokenizer_version`, and the Worker refuses to serve on a mismatch.

### 7.2 Impact precomputation (BM25F)
For term `t` and doc `d`, with fields title (T) and abstract (A):
```
tf~(t,d) = Σ_f w_f · tf_f(t,d) / (1 − b + b · len_f(d)/avgdl_f)        w_T = 3.0, w_A = 1.0, b = 0.75
impact(t,d) = idf(t) · tf~ · (k1 + 1) / (tf~ + k1)                        k1 = 1.2
idf(t) = ln(1 + (N − df + 0.5)/(df + 0.5))                                 (global N, df)
q(t,d)  = clamp(round(impact / impact_scale), 1, 255)                      u8 quantisation
```
`impact_scale` is chosen so the 99.9th percentile of impacts maps to 255.

### 7.3 Dictionary
- **Root** (`lex/root.bin`): `u32 n_blocks`, then per block: `first_term` string. It is loaded once per isolate (~730 entries, ~15 KB).
- **Dictionary block** (`lex/d{blk}.bin`): 4,096 terms, **front-coded** (shared-prefix length `varint`, suffix string). Per term:

| Field | Type |
|---|---|
| `df` | varint |
| `loc_kind` | u8 (0 = pack, 1 = long list) |
| `file_id` | varint |
| `offset` | varint (byte offset within the file payload) |
| `length` | varint |
| `max_impact` | u8 |

### 7.4 Postings (`lex/p{pack}.bin`, kind 5)
Postings of terms in dictionary order are concatenated into packs of ~96 KB, so a query's terms often share packs. Each postings list is **impact-ordered in segments**:
```
varint n_segments
repeat n_segments (descending impact):
  u8     impact
  varint count
  BP128  delta-coded ascending doc_ids
```
### 7.5 Long lists (`lex/l{pack}.bin`, kind 6)
Terms with `df > 20,000` are **statically pruned** to their top 20,000 postings by impact (Carmel et al.). They use the same segment encoding, packed several per file. The dictionary flags them `loc_kind = 1`, and the manifest records the prune parameters.

### 7.6 Query evaluation (score-at-a-time, normative behaviour)
1. Look up the dictionary entries for the query terms (≤ 12 terms after parsing, including bigrams).
2. Fetch the needed packs and long-list files (deduplicated).
3. Merge the segments of all terms in **descending impact** order into an accumulator `Map<doc_id, u16>` (a `Uint16Array` keyed by a sparse hash).
4. **Early termination:** stop when the *work-unit budget* (default 200k postings) is consumed, or when the next segment's impact × remaining terms can't lift a document beyond the current top-k threshold (Anh & Moffat anytime ranking).
5. Return the top 300 `(doc_id, score)` pairs.

## 8. IVF vector index
- Model: the bake-off winner (default `bge-m3`, 1024-d, L2-normalised).
- **Projection** (`vec/proj.bin`): `u16 D, u16 D', f32 mean[D], f32 W[D×D']` (PCA, or identity-truncation for Matryoshka models).
- **Centroids** (`vec/centroids.bin`): `u32 K, u16 D', f16 C[K×D']`, from spherical k-means in projected space. **Balanced:** clusters over 2× the mean size are split during build.
- **Cluster file** (`vec/k{c}.bin`, kind 9):
```
u32   n
u32   doc_ids[n]                 (ascending)
u8    codes[n × 128]             1024-bit sign codes of the full vector
i8    v[n × 256]                 projected vector, symmetric int8 quantisation
f16   scale[n]
```
- **Query (normative):** project q → top `nprobe` centroids by dot product → Hamming top-400 over the codes (`popcount(x XOR q_code)`, 32 × u32 per vector) → int8 dot-product rescoring → top 100 by approximate cosine.
- **Quality contract:** the builder runs the recall check (Recall@100 vs exact float cosine on 1,000 dev queries) and **MUST** fail if it is below 0.93. The measured value is written to the manifest.

## 9. Graph blocks (`graph/g{blk}.bin`, kind 10)
Block `blk = doc_id >> 9`. Payload has three sections, each a CSR:
```
section OUT:  u32 off[513]; neighbours (BP128 delta-coded per node, ascending doc_id)
section IN:   u32 off[513]; neighbours (same), plus u8 in-score per neighbour (citerank_p of the citing paper)
section SIM:  u32 off[513]; per neighbour: u32 doc_id, u8 score, u8 components (cocite, coupling, emb_sim: 3 × 2-bit buckets + 2 spare)
```
Only **in-corpus** edges are stored. External reference counts live in the doc store.

## 10. ID map (`idmap/{hh}.bin`, kind 11)
Key = `xxhash64("doi:" + lower(doi))`, `"arxiv:" + id_without_version`, or `"oa:W" + n`. Bucket = high byte of the hash (256 files). Payload: sorted `u64 key[]`, then `u32 doc_id[]`. Lookup is a binary search. Collisions are verified against the doc record.

## 11. Entities (authors, topics, venues)
- `ent/a{blk}.bin`: author blocks (1,024 authors). Per author: name, ORCID, institution, h-index (in corpus), works count, top-50 doc IDs by citations (delta-coded), top-20 co-author IDs, top-5 topic IDs.
- `ent/t*.bin`, `ent/v*.bin`: topic/venue records + `topic_year_stats` series + rising-paper doc IDs.
- Author external IDs (OpenAlex A-ids) → entity IDs through the same ID-map mechanism (`"oa:A" + n`).

## 12. Suggest (`suggest/{prefix}.bin`, kind 12)
Partitioned by the first 2 normalised characters (3 for the 50 most common prefixes). Entries are sorted by weight: `(label string, kind u8 [paper|author|topic|venue], ref u32, weight u16)`. Up to 2,000 per file. The browser filters by the full typed prefix.

## 13. D1 schema (`rpde-db`, mutable data only)
```sql
-- ===== delta segment (papers since last compaction) =====
CREATE TABLE delta_papers (
  id            INTEGER PRIMARY KEY,            -- provisional doc id: 2^31 + seq (never collides with base ids)
  openalex_id   INTEGER, doi TEXT, arxiv_id TEXT,
  title         TEXT NOT NULL, abstract TEXT, authors_json TEXT NOT NULL, venue_name TEXT,
  authors       TEXT NOT NULL DEFAULT '',       -- space-joined names; FTS5 external content reads it by name (ADR-022)
  year          INTEGER, pub_date TEXT, field INTEGER, subfield INTEGER, flags INTEGER NOT NULL DEFAULT 0,
  refs_json     TEXT,                           -- base doc ids this paper cites (resolved at ingest)
  vec_bin       BLOB,                           -- 128 bytes
  vec_i8        BLOB,                           -- 256 bytes + 2-byte f16 scale
  embed_model   TEXT,
  source        TEXT NOT NULL,                  -- arxiv|openalex
  source_updated_at TEXT NOT NULL,
  ingested_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE UNIQUE INDEX ux_delta_doi   ON delta_papers(doi)      WHERE doi IS NOT NULL;
CREATE UNIQUE INDEX ux_delta_arxiv ON delta_papers(arxiv_id) WHERE arxiv_id IS NOT NULL;
CREATE INDEX ix_delta_embed ON delta_papers(id) WHERE vec_bin IS NULL;

CREATE VIRTUAL TABLE delta_fts USING fts5(
  title, abstract, authors,
  content='delta_papers', content_rowid='id',
  tokenize='porter unicode61 remove_diacritics 2'
);
-- kept in sync by explicit statements in the ingest code (same batch), not triggers.
-- Every delta_fts column must exist by name in delta_papers: remote D1 rejects every MATCH otherwise
-- (spike 03; enforced by a schema test).

-- Packed delta vectors: one row per chunk of ≤ 8,192 papers, rebuilt by the daily cron after embedding.
-- A search reads 1–2 rows here instead of one row per delta paper (ADR-022).
CREATE TABLE delta_vec_pack (
  chunk      INTEGER PRIMARY KEY,
  first_id   INTEGER NOT NULL,
  ids        BLOB NOT NULL,               -- u32 LE doc ids (low 31 bits), count = length/4
  bins       BLOB NOT NULL,               -- count × 128 bytes, same order as ids (≤ 1 MiB, D1 row limit 2 MB)
  built_at   TEXT NOT NULL
);

CREATE TABLE ingest_state (source TEXT PRIMARY KEY, watermark TEXT NOT NULL, cursor TEXT, updated_at TEXT NOT NULL);
CREATE TABLE retractions (doi TEXT PRIMARY KEY, kind TEXT NOT NULL, notice_date TEXT, updated_at TEXT NOT NULL);
CREATE TABLE compaction_log (index_version INTEGER PRIMARY KEY, max_delta_id INTEGER NOT NULL, deployed_at TEXT NOT NULL);

-- ===== users =====
CREATE TABLE users (
  id TEXT PRIMARY KEY,                        -- uuid v7
  github_id INTEGER UNIQUE NOT NULL, login TEXT NOT NULL, display_name TEXT,
  role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user','admin')),
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE sessions (
  id_hash TEXT PRIMARY KEY,                   -- sha256 of the opaque session token
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  expires_at TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX ix_sessions_user ON sessions(user_id);
CREATE TABLE libraries (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  name TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 100), is_public INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE library_items (
  library_id TEXT NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
  paper_key TEXT NOT NULL,                    -- stable external key: 'oa:W…' | 'arxiv:…' | 'doi:…'
  note TEXT CHECK (note IS NULL OR length(note) <= 2000),
  added_at TEXT NOT NULL DEFAULT (datetime('now')),
  PRIMARY KEY (library_id, paper_key)
) WITHOUT ROWID;
CREATE TABLE saved_searches (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  query TEXT NOT NULL, filters_json TEXT, feed_token TEXT UNIQUE NOT NULL,   -- for private RSS URL
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE deep_runs (
  id TEXT PRIMARY KEY, user_id TEXT, mode TEXT NOT NULL CHECK (mode IN ('deep','ask')),
  question TEXT NOT NULL, status TEXT NOT NULL, result_json TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
```
**Why `paper_key` instead of a doc ID in user tables:** internal doc IDs change at every compaction (re-clustered ordering), while external keys are stable. The Worker and browser resolve a key to a doc ID through the ID map of the active version.

## 14. Durable Object storage
| DO | Tables (SQLite) | Key |
|---|---|---|
| `BudgetDO` (singleton `"global"`) | `budget(day, bucket, used, cap)`, `quota(day, subject, feature, used)`, `rate(subject, window_start, count)` | Atomic reserve/reconcile. Rows older than 7 days are purged by an alarm. |
| `DeepSearchDO` (per run) | `state(k, v)`, `candidates(doc_key, score, judged, reason)`, `events(seq, json)` | Alarm-driven steps. The final result is copied to D1 `deep_runs`. |
| `EventDO` (4 shards by hash of `query_hash`) | `impr(day, qh, doc_key, pos, n)`, `click(day, qh, doc_key, pos, n)`, `queries(day, qh, text_sample, n)` | Aggregates only, no raw per-user logs. Pulled weekly by CI via an admin endpoint. |

## 15. Size and write-budget math (summary)
| Item | Estimate | Budget |
|---|---|---|
| Index size | ~1.95 GB / ~15.4k files | ≤ 19k files, ≤ 20 MiB/file |
| D1 delta (1 week, ~10k papers) | ~10k rows + ~10k FTS rows ≈ 20–40 MB | 5 GB, 100k writes/day |
| D1 user data | < 50 MB | — |
| DO storage | < 100 MB | 5 GB |
