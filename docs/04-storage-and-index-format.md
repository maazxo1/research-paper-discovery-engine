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
| PAPER display data (result cards) | Card store (§5.1), read by the browser | `delta_papers` |
| PAPER full record (paper page) | Doc store (§5.2), read by the browser | `delta_papers` |
| PAPER ranking attributes | Feature store (§6), Worker hot set | `delta_papers` columns |
| PAPER text index | Hashed postings packs + tails (§7) | `delta_fts` (FTS5) |
| PAPER embedding | IVF index (§8) | `delta_vec_pack`, `delta_papers.vec` |
| CITATION | CSR graph (§9) | `delta_papers.refs_json` |
| SIMILAR | Graph block `sim` section (§9) | — (computed at compaction) |
| EXTERNAL_ID | ID map (§10) | `delta_papers.doi`, `arxiv_id`, `openalex_id` |
| AUTHOR, VENUE, TOPIC | Entity blocks (§11) | — |
| USER, LIBRARY, SAVED_SEARCH | — | D1 (§13) |
| Budgets, rate limits | — | Durable Object (§14) |

## 2. Segment layout and file budget (format v2, ≈ 1M papers)
Format v2 (ADR-025) is designed around what [spike 02](spikes/spike-02-static-assets.md) measured on Workers Free: every `ASSETS.fetch` counts toward the **50-subrequest** cap, `Range` is ignored (each read costs the whole file), and receiving data costs **~1.5–2 ms CPU per MB**. Each file therefore has one reader: the **Worker** (W) reads only what candidate generation and ranking need, and the **browser** (B) reads everything used for display, which is free, unlimited and kept by the HTTP cache. Format v1 was never built.

```
path                                   content                                   files     bytes     reader
/idx/manifest.json                                                                1
-- Worker hot set: loaded lazily, once per isolate, cached by index_version
/idx/v{N}/vec/centroids.bin            ~2,050 int8 centroids (1024-d) + ranges   1         ~2.1 MB   W
/idx/v{N}/model/ltr.bin                GBDT model (flattened)                    1         <1 MB     W
/idx/v{N}/feat/f{chunk:02}.bin         ranking features, 12 B/doc × 32,768       32        ~12 MB    W
/idx/v{N}/feat/prior.bin               citation level, 4 bits/doc (§6.1)         1         ~0.5 MB   W
-- Worker per-search reads
/idx/v{N}/lex/h{pack:05}.bin           hashed packs: term directory + heads      ~3,900    ~250 MB   W
/idx/v{N}/lex/t{file:04}.bin           long-list tails (~128 KB)                 ~1,200    ~150 MB   W
/idx/v{N}/vec/k{cluster:04}.bin        1024-bit sign codes, ~488 docs (~62 KB)   ~2,050    ~128 MB   W
-- Browser reads (and the separate rerank call, §5.1)
/idx/v{N}/card/c{blk:05}.bin           result cards, 512 docs (~150 KB)          ~1,960    ~290 MB   B
/idx/v{N}/docs/b{blk:05}.bin           full records, 512 docs                    ~1,960    ~750 MB   B
/idx/v{N}/graph/g{blk:05}.bin          out + in + sim, 512 nodes                 ~1,960    ~200 MB   B, W(deep)
/idx/v{N}/idmap/{hh}.bin               external id → doc id                      256       ~40 MB    W, B
/idx/v{N}/suggest/{prefix}.bin         autocomplete partitions                   ~260      ~20 MB    B
/idx/v{N}/ent/a{blk:04}.bin            author blocks (4,096 authors)             ~380      ~60 MB    B
/idx/v{N}/ent/t{blk:02}.bin, venues    topic/venue blocks                        ~20       ~2 MB     B
TOTAL index ≈ 14,000 files, ≈ 1.9 GB  (+ SPA ≈ 60 files)  → headroom ≈ 5,000 files under the 19,000 guard
```
The builder **MUST** fail the build if the total file count exceeds **19,000** or any file exceeds **20 MiB** (safety margins under 20,000 and 25 MiB).

### 2.1 Per-search read budget (normative)
This table is the **Worker's** budget, used by the server fallback (`SEARCH_READ_LIMITS`). The browser has no CPU limit, so it has its own, larger budget (ADR-048): **≤ 38 reads and ≤ 3 MB**, with cluster files within 1.5 MB. Which clusters it opens is described in [06](06-search-ranking.md) §3.2.

| Wave | Reads | Bytes | When |
|---|---|---|---|
| A | ≤ 12 hashed packs + 8–12 cluster files, ≤ 20 reads | ≤ 1.3 MB | always, in parallel with the query embedding and the D1 delta batch |
| B | ≤ 2 tail files | ≤ 256 KB | only when early termination shows a tail could still change the top 300 |
| Hot set | ≤ 4 files | ≤ 2.5 MB | only in a cold isolate (§2.3) |

The server fallback always probes the best 8 clusters and adds probes 9–12 while wave A stays within 20 reads and the cluster files within 0.75 MB; it knows every cluster file's size from `first_doc` before reading (`clusterFileBytes`). A standard search therefore makes **≤ 22 asset reads** and **≤ 1.6 MB** in **≤ 2 dependent waves**, leaving room under the 50-subrequest cap for AI, D1 and DO calls. Measured with dummy files of these sizes (spike 02b): **4 ms CPU p50, 5 ms max** for waves A + B.

### 2.2 Doc-id order
Doc ids are assigned **cluster-major**: papers are sorted by IVF cluster, then by year descending. Papers that are similar end up in the same card, doc and graph blocks, so a results page touches few blocks, and each cluster file covers one contiguous id range (stored in `centroids.bin`).

### 2.3 Hot-set warm-up (normative)
Loading the whole hot set (~15 MB at 1M papers) in one request would cost ~20–27 ms CPU (spike 02b). A new isolate therefore loads it in stages, each stage within one request's budget:
1. First request: `ltr` and `prior` (~0.6 MB at 1M papers; the server fallback also loads `centroids`, ~2.4 MB) plus the feature chunks of the current candidates, at most **2** chunks.
2. Each later request loads at most **4** more missing chunks that its candidates need.
Until a chunk is loaded, its documents get **missing** feature values. The GBDT's default-direction handling scores them, and the response carries `degraded:["warming"]`. Measured: a cold request loading 4 chunks plus a full search read pattern costs 9–10 ms CPU.

## 3. Conventions
- Byte order: **little-endian**. Types: `u8, u16, u32, u64, i8, f16, f32`. `f16` is IEEE binary16, rounded to nearest-even from f32 (identical to numpy's `float32 → float16` cast; `@rpde/codecs` `f32ToF16`).
- Bit arrays (title bits, flag sets): **LSB-first**, bit `i` = `(byte[i >> 3] >> (i & 7)) & 1`.
- `varint`: unsigned LEB128. `svarint`: zigzag + LEB128.
- **Bit-packed blocks (BP128):** integers in groups of 128, each group prefixed with a `u8` bit width `b`, then `ceil(128·b/8)` bytes. The final partial group is varint-encoded.
- **Delta coding:** sorted ID lists store `id[0]` and then the gaps `id[i]−id[i−1]`.
- Strings: UTF-8, length-prefixed with `varint`. Text is NFC-normalised.
- Compression: a whole payload **MAY** be raw-deflated (`flags.bit0`). Files the Worker reads (feature chunks, centroids, packs, tails, clusters) are stored raw: on Cloudflare, inflating a payload in JavaScript costs more CPU than receiving the extra bytes (Phase 2 exit profile: inflating two 384 KiB feature chunks was ~3 ms of a fresh isolate's first search). Only files the browser alone reads (suggest) deflate the whole payload. Block stores compress per record instead (§5). Writers and readers both use fflate (`@rpde/codecs` `deflateRecord` / `inflateRecord`) so rebuilds are byte-identical on any Node version; readers inflate into a buffer pre-sized from `raw_len`.
- Checksum: xxHash32 (seed 0) of header bytes 0–23 followed by the payload as stored (compressed or not), so a flipped bit anywhere in the file is detected, before any inflate. Readers **MUST** reject a non-zero `reserved` field. Term hashes are xxHash64 (seed 0) of the term's UTF-8 bytes. Both are pure TypeScript in `@rpde/codecs`, checked against the official xxHash sanity vectors.

### 3.1 Common file header (32 bytes, every `.bin`)
| Offset | Type | Field |
|---|---|---|
| 0 | u8[4] | magic `"RPDE"` |
| 4 | u16 | `kind` (1 doc, 8 centroids, 9 cluster, 10 graph, 11 idmap, 12 suggest, 13 entity, 14 model, 15 lexpack, 16 lextail, 17 card, 18 feature; 2–6 were v1 kinds and 7 (projection) was retired by ADR-027; retired numbers are never reused) |
| 6 | u16 | `format_version` (2; v1 was never built) |
| 8 | u32 | `flags` (bit0 raw-deflate payload) |
| 12 | u32 | `item_count` |
| 16 | u32 | `payload_len` (stored bytes) |
| 20 | u32 | `raw_len` (uncompressed bytes) |
| 24 | u32 | `checksum` (xxHash32 of bytes 0–23 + stored payload) |
| 28 | u32 | reserved (0) |

Readers **MUST** reject unknown `magic` or a `format_version` greater than they support. They **SHOULD** support `format_version` N and N−1.

**Freeze rule:** a format version is frozen when the first index built with it is deployed (the Phase 1 exit). Until then, changes amend the current version in place and are recorded as ADRs (ADR-027 amended v2 before any deployment). After the freeze, any change to an encoder bumps `format_version`; the golden binaries (`packages/index-format/test/__snapshots__/golden-v2.hex`) make every byte change visible in review.

## 4. Manifest (`/idx/manifest.json`)
```jsonc
{
  "index_version": 12,                       // monotonically increasing
  "format_version": 2,
  "built_at": "2026-12-27T03:14:00Z",
  "git_sha": "…",
  "corpus": { "n_docs": 1004213, "snapshot": "openalex-2026-11-30", "delta_watermark": "2026-12-27T00:00:00Z" },
  "lexical": { "avgdl_title": 9.8, "avgdl_abstract": 171.3, "k1": 1.2, "b": 0.75,
               "field_weights": { "title": 3.0, "abstract": 1.0 }, "impact_scale": 0.0371,
               "n_terms": 2913344, "n_packs": 3900, "head_cap_bytes": 8192,
               "prune_threshold_df": 20000, "prune_keep": 20000 },
  "vector": { "model": "@cf/qwen/qwen3-embedding-0.6b", "dim": 1024,
              "query_instruction": "Given a web search query, retrieve relevant passages that answer the query",
              "k": 2049, "code_bits": 1024,
              "nprobe_default": 8, "nprobe_max": 12,
              "ann_10_in_100": 0.84, "ann_100_in_100": 0.59 },
  "features": { "chunk_docs": 32768, "record_bytes": 12 },
  "ltr": { "model_version": "ltr-2026-12-26", "n_trees": 120, "features": ["…"] },
  "prior": { "signal": "cites_log", "beta": 1 },   // optional: citation boost (§6.1)
  "files": { "count": 16012, "bytes": 2147483648, "sha256_tree": "…" }
}
```
The manifest is validated by a Zod schema in `@rpde/index-format` and cached per isolate.

## 5. Card store and doc store (browser-side)
The Worker does not read paper text during a search (ADR-025). Text lives in two block stores that the browser reads directly. Both use the same container: block `blk = doc_id >> 9` (512 docs), payload `u32 offsets[item_count+1]` (compressed byte offsets), `u32 raw_len[item_count]` (uncompressed length of each record), then the records, **each compressed individually with raw deflate** (header `flags.bit0 = 0`). A reader inflates only the records it needs into an output buffer pre-sized from `raw_len` (fflate `inflateSync(src, { out })`, ~0.005 ms per record; ADR-021). Pre-sizing matters: the Phase 1 bench measured 25 card-sized records at 0.11 ms pre-sized vs ~1.0 ms with a growing buffer and ~1.8 ms through `DecompressionStream("deflate-raw")` (stream setup dominates for small records). Writers use fflate `deflateSync` at level 9 (deterministic across platforms, unlike zlib across versions).

### 5.1 Card store (`card/c{blk}.bin`, kind 17)
Everything a result card shows, and the text the cross-encoder scores.

| Field | Encoding |
|---|---|
| `key` | string: the paper's public key (`oa:W…`, else `arxiv:…`, else `doi:…`, else `s2:…`; §10) |
| `title` | string |
| `authors` | varint n_total, varint n_shown (≤ 3), then n_shown × name string |
| `venue_short` | string |
| `year` | u16 |
| `cites` | varint |
| `flags` | u8 (bit0 is_oa, bit1 retracted, bit2 preprint) |
| `snippet` | string: the first ~300 characters of the abstract, cut at a word boundary |

The `key` was added in Phase 1 (before any deploy): without it, a result list, reference list or citation list could only link to paper pages after reading each paper's doc block (~480 KB, mostly abstracts). It costs ~14 bytes per card. The builder fails if any paper has no key.

Block ≈ 150 KB (measured: 167 KB for 512 recent arXiv papers). Cluster-major doc ids (§2.2) keep a results page to a few blocks. For the rerank call ([06](06-search-ranking.md) §6) the browser sends the titles and snippets from these cards; the Worker does not read them.

### 5.2 Doc store (`docs/b{blk}.bin`, kind 1)
The full record for the paper page.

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
| `n_refs_external` | varint (references outside the corpus) |

Typical block ≈ 400 KB (measured: 479 KB for 512 recent arXiv papers, whose abstracts run long; re-measured on the corpus in step 1.5).

## 6. Feature store (`feat/f{chunk}.bin`, kind 18, Worker hot set)
Chunk `c = doc_id >> 15` (32,768 docs). Payload = a packed array of **12-byte records**, viewed zero-copy as `Uint8Array`/`DataView`. It holds everything filters and LTR need, so ranking never touches text.

| Offset | Type | Feature |
|---|---|---|
| 0 | u8 | `year` − 1900 (0 = unknown) |
| 1 | u8 | `field` index (dictionary in the manifest) |
| 2 | u16 | `subfield` index |
| 4 | u8 | `flags`: bit0 is_oa, bit1 retracted, bit2 has_abstract, bit3 preprint, bit4 survey-like title |
| 5 | u8 | `cites_log` = round(16·log2(1+cited_by_total)) |
| 6 | u8 | `velocity` = round(16·log2(1+cites_last_2y)) |
| 7 | u8 | `citerank_p` (percentile ×255) |
| 8 | u8 | `pagerank_p` (percentile ×255) |
| 9 | u8 | `cite_pctl_age` (within year and field, ×255) |
| 10 | u8 | `venue_prior` (quantised) |
| 11 | u8 | reserved (0) |

The IVF cluster of a document is implied by its id range (§2.2, §8), so it is not stored. Filters are predicates over these records, with no per-document object allocation.

### 6.1 Citation levels (`feat/prior.bin`, kind 19, Worker hot set)
One 4-bit level per doc (two docs per byte, low nibble first): the feature named by the manifest's `prior.signal`, scaled from 0–255 to 0–15. The Worker loads the file whole, once per isolate. Feature chunks load a few at a time (§2.3), so a boost taken from them would lift some papers and not others on a new isolate, and the same search would give different orders. If the file cannot be read, no paper is boosted and the response carries `degraded:["prior"]`. An index without `prior` in its manifest has no boost.

## 7. Inverted index

### 7.1 Tokenisation (package `@rpde/tokenizer`, normative)
The analyzer follows Lucene/Anserini's English analyzer, with rules for scientific text (ADR-026). Per field:
1. **NFC**, then split into raw words: maximal runs of Unicode letters, marks and digits (and soft hyphens), joined by `- ‐ ‑ . ' ’ ʼ` when a letter or digit follows. Splitting uses this Unicode-property regex, not `Intl.Segmenter` (its output depends on each runtime's ICU data). Token offsets refer to the NFC text.
2. **Possessive removal:** a trailing `'s` / `’s` is dropped (`BERT's` → `BERT`).
3. **Fold:** NFKD (ligatures, full-width, superscripts, math alphanumerics) → strip combining diacritics U+0300–U+036F only (marks of other scripts carry meaning and stay) → lowercase → remove apostrophes and soft hyphens (`don't` = `dont`) → NFC. Tokens longer than 64 characters are dropped.
4. **Stopwords:** Lucene's 33-word English list, fixed in the package.
5. **Stemming:** Snowball English (Porter2), current official revision, on words of `a-z` only. Words with digits or non-Latin letters are indexed as folded.
6. **Compounds:** a hyphen always splits; a dot splits unless it sits between two digits (`1.5b` stays whole). A compound emits each part (stopwords dropped) and the joined form without hyphens (`gpt-4` → `gpt`, `4`, `gpt4`; `u-net` → `u`, `net`, `unet`).
7. **Acronyms:** an ALL-CAPS word (≥ 2 letters) also emits its unstemmed form when the stem differs (`ROUGE` → `roug`, `rouge`), and is kept even if it is a stopword (`IT`). A plural acronym (`LLMs`, `CNNs`, `GPUs`) is reduced to the singular. Text that is mostly capitals (≥ 4 words, more than half ALL-CAPS) gets no acronym treatment.
8. **Bigrams:** `"w1 w2"` (one space) of adjacent primary terms (the stem, or the joined form of a compound), only across whitespace: stopwords and punctuation break the chain. Indexed only if df ≥ 10 at build time.
9. **Fielded terms:** `a:{surname}` (last name, or the part before a comma; generational suffixes skipped; folded, unstemmed) and `v:{token}` (venue tokens, folded, unstemmed, no stopwords or bare numbers).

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

### 7.3 Term → pack (no dictionary)
Format v2 has no separate dictionary. A term goes straight to its pack: `pack = xxhash64(term) mod n_packs` (`n_packs` in the manifest), so lexical lookup costs one read per term and no extra wave. The builder picks `n_packs` so the 99th-percentile pack is ≤ 96 KB. Prefix and wildcard queries are not supported by the inverted index (autocomplete uses `suggest/`).

### 7.4 Hashed pack (`lex/h{pack}.bin`, kind 15)
```
u32    n_terms
u64    term_hash[n_terms]            ascending (binary search; full 64-bit xxhash, builder fails on a collision)
repeat n_terms (fixed 24-byte entries, O(1) access after the search):
  u32    df
  u8     max_impact
  u32    head_off, head_len          head postings, offsets within the payload
  u16    tail_file                   0xFFFF = no tail
  u32    tail_off, tail_len
  u8     tail_max_impact
heads…
```
A **head** is the highest-impact part of a term's postings list, capped at `head_cap_bytes` (8 KB). Short lists fit entirely in their head. Postings are **impact-ordered in segments**:
```
varint n_segments
repeat n_segments (descending impact):
  u8     impact
  varint count
  BP128  delta-coded ascending doc_ids
  u8     title_bits[ceil(count/8)]   1 = the term occurs in the title (feeds title_coverage / title_phrase)
```

### 7.5 Tails (`lex/t{file}.bin`, kind 16)
The rest of a long list, in the same segment encoding, packed several terms per ~128 KB file. Terms with `df > 20,000` are **statically pruned** to their top 20,000 postings by impact (Carmel et al.); the manifest records the parameters.

### 7.6 Query evaluation (score-at-a-time, normative behaviour)
1. Hash the query terms (≤ 12 after parsing, including bigrams) and fetch their packs, deduplicated, in **wave A** together with the dense cluster files.
2. Merge the head segments of all terms in **descending impact** order into an accumulator (`Uint16Array` keyed by a sparse hash).
3. **Early termination:** stop when the work-unit budget (default 200k postings) is used, or when the next segment's impact × remaining terms cannot lift a document past the current top-300 threshold (Anh & Moffat anytime ranking).
4. **Wave B:** if a term has a tail and `tail_max_impact` could still change the top 300, fetch that tail. At most 2 tails per search, highest `tail_max_impact` first.
5. Return the top 300 `(doc_id, score)` pairs plus per-doc title-hit counts.

The early-termination test only applies once the top 300 is full. After an early stop or a skipped tail, the top-300 **set** is exact but scores inside it may be partial (anytime ranking); the fusion uses ranks, and the LTR stage reorders the set.

**Negations (`-term`, at most 4)** are exact, not best-effort: the head postings of a negated term are read in wave A, and its tail, if any, is read right after wave A and before the merge, taking the first share of the 2-tail quota. If the quota cannot cover every negated tail, the response carries `degraded: ["partial-exclusion"]`. Only a negated term long enough to have a tail adds that round trip.

## 8. IVF vector index
Amended by ADR-027 after the Phase 1 sample build measured the original layout (§8.1).
- Model: **Qwen3-Embedding-0.6B** (`@cf/qwen/qwen3-embedding-0.6b`, 1024-d, L2-normalised), the bake-off winner (ADR-030). Papers are embedded without a prompt; queries with the instruction recorded in `vector.query_instruction`. The Worker uses the index's vectors only if `vector.model`, `dim` and `query_instruction` equal its own embedder (`apps/worker/src/embedder.ts`); otherwise it answers lexically with `degraded: ["dense"]`. Parity with the local GPU build is verified ([spike 05b](spikes/spike-05b-qwen3-parity.md); bge-m3 in [spike 05](spikes/spike-05-embedding-parity.md)).
- **Clustering:** balanced spherical k-means on the **full** 1024-d vectors, ~488 docs per cluster (K ≈ N / 488: 211 for the 98,821-paper sample after splitting, ~2,140 for the 1,044,636-paper corpus). K-means trains on 256 vectors per centroid and assigns every vector, reading the float16 file in blocks (ADR-037). Clusters over 2× the mean size are split during build. Clusters are numbered along the first principal direction of the centroids, so neighbouring clusters share card, doc and graph blocks.
- **Centroids** (`vec/centroids.bin`, kind 8, hot set): `u32 K, u16 D, f16 scale[K], i8 C[K×D], u32 first_doc[K+1]`, symmetric int8 per centroid. `first_doc` gives each cluster's contiguous doc-id range (§2.2) and, through `clusterFileBytes(n)`, its file size.
- **Cluster file** (`vec/k{c}.bin`, kind 9), ~62 KB at 488 docs, stored uncompressed and read as a zero-copy view:
```
u32   n                          doc ids are first_doc[c] … first_doc[c]+n−1 (implicit)
u8    codes[n × 128]             1024-bit sign codes of the full vector (bit i = v[i] > 0, LSB-first)
```
- **Query (normative):**
  1. Score every centroid with the float query: `(C[c] · q) × scale[c]`.
  2. Probe the top 8 clusters, plus probes 9–12 while the read and byte budgets allow (§2.1).
  3. Score every candidate **asymmetrically**: `Σ q[i]` over the set bits of its code, which ranks exactly like `q · sign(x)`. The Worker builds one 256-entry lookup table per code byte (128 × 256 floats) and then needs 128 table lookups per candidate.
  4. Return the top 100.
- **Delta segment:** the D1 delta pack stores the same 1024-bit codes and is scored the same way.
- **Quality contract:** the pipeline measures **10@100**, the share of the exact top 10 found in the ANN top 100, using 1,000 held-out paper vectors as queries (each paper excluded from its own lists). The build **MUST** fail below **0.80**. It also reports 100@100 (the exact top-100 overlap) without a gate. Both values go into the manifest. End-task quality is measured on LitSearch in [08](08-evaluation-plan.md) (ablation B vs B1).
- **Measured CPU** (`pnpm --filter @rpde/bench bench:dense`, Node on the dev PC): probe choice 0.16 ms at K = 213 and **1.49 ms at K = 2,050**; lookup-table build plus scoring 3,904 / 5,856 codes with top 100: 0.45 / 0.73 ms (p50).
- **Scale levers for 1M papers (Phase 3):** probing ~2,050 centroids costs ~2M int8 multiply-adds (~1.5 ms) per query. If that breaks the CPU budget, a two-level probe (~45 coarse groups, then the members of the best groups) cuts it ~10×. If recall drops at 1M, spilling (assigning boundary documents to a second cluster, as in SOAR) raises probe recall at the cost of larger files.

### 8.1 Why this layout (measured on the 98,821-paper sample, 2026-12-23)
The first layout (PCA-128 projection, ~244 docs per cluster, probing in the projected space, Hamming top-400, int8 rescoring in 128-d) measured **Recall@100 = 0.55** against exact cosine, far below its 0.93 gate. A stage-by-stage diagnosis found:

| Measurement | Result |
|---|---|
| PCA 1024 → 128 | keeps 67% of the variance; exact cosine *in* PCA-128 recovers only 0.60 of the true top 100 |
| Hamming top-400 shortlist | loses nothing (same recall as rescoring all candidates) |
| Exact top-100 overlap of any compact code | ≤ 0.65 even with exact probing: near-ties around rank 100 reorder under any 1- or 2-bit code |
| Same codes, measured as 10@100 | within 0.003 of exact rescoring: the code is good at what matters |

On the **597 LitSearch text queries** (embedded with bge-m3, the embedder at the time, on the local GPU), gold-paper Recall@20:

| Configuration | Gold R@20 |
|---|---|
| Exact dense search (float, all papers) | **0.618** |
| Brute force over all papers, 1-bit asymmetric | 0.564 |
| Brute force over all papers, 2-bit (sign + magnitude) asymmetric | 0.570 |
| First layout (PCA-128 probe, 244/cluster, 8 probes, int8-128 rescoring) | 0.399 |
| **This layout** (full-dim probe, 488/cluster, 8 probes, 1-bit asymmetric) | **0.475** |
| This layout with 12 probes | 0.502 |
| This layout with 32 probes (over the read budget; for reference) | 0.531 |

So the layout gains about +0.08–0.10 over the first one, with the same bytes per cluster file and one fewer hot-set file. About 0.05 of the remaining gap is the 1-bit code itself (2 bits barely help) and the rest is probing under the read budget. Text queries probe worse than paper queries because they lie farther from the abstracts they match. The diagnosis scripts' method is recorded here; ablations B, B1 and B2 in [08](08-evaluation-plan.md) repeat the end-to-end comparison inside the full hybrid pipeline.

**With Qwen3-Embedding-0.6B (ADR-030)** the same layout does better: 10@100 = **0.931** (bge-m3: 0.837) at K = 211, and LitSearch gold R@20 is 0.611 for B1 against 0.692 exact ([results](results/litsearch-sample.md)). The gap to exact search narrows from 0.13 (bge-m3: 0.481 vs 0.613) to 0.08.

## 9. Graph blocks (`graph/g{blk}.bin`, kind 10)
Block `blk = doc_id >> 9`. Payload has three sections, each a CSR:
```
u32 out_len, in_len, sim_len   (section sizes)
section OUT:  u32 off[n+1]; per node: varint count, BP128 delta-coded ascending doc_ids
section IN:   u32 off[n+1]; per node: varint count, BP128 delta-coded ascending doc_ids, u8 in-score[count] (citerank_p of the citing paper)
section SIM:  u32 off[n+1]; per node: varint count, count × (u32 doc_id, u8 score, u8 components: cocite, coupling, emb_sim as 3 × 2-bit buckets + 2 spare), best first
```
Only **in-corpus** edges are stored. External reference counts live in the doc store. Readers: the browser (paper page, graph view, "similar papers") and Deep Search, also in the browser (citation expansion), never the standard search path.

## 10. ID map (`idmap/{hh}.bin`, kind 11)
`idmap/recent-arxiv.bin` has the same layout and holds only the arXiv ids submitted in the build month and the three months before it, so the daily ingest can skip known papers with one small read (ADR-040).

Key = `xxhash64("doi:" + lower(doi))` (a `https://doi.org/` or `doi:` prefix is removed first), `"arxiv:" + lower(id_without_version)`, `"oa:W" + n`, or `"s2:" + corpus_id` (Semantic Scholar; LitSearch papers that have no other id). Every id a paper has is indexed. The paper's **public key** (`paperKey` in `@rpde/index-format`, stored on its card) is the first of OpenAlex, arXiv, DOI and S2 it has; `parsePaperKey` maps a public key, or a pasted `W…` id, DOI or DOI URL, back to its id-map key. Bucket = high byte of the hash (256 files). Payload: sorted `u64 key[]`, then `u32 doc_id[]`. Lookup is a binary search. Collisions are verified against the doc record.

## 11. Entities (authors, topics, venues)
- `ent/a{blk}.bin`: author blocks (4,096 authors, ~160 KB). Per author: name, ORCID, institution, h-index (in corpus), works count, top-50 doc IDs by citations (delta-coded), top-20 co-author IDs, top-5 topic IDs.
- `ent/t*.bin`, `ent/v*.bin`: topic/venue records + `topic_year_stats` series + rising-paper doc IDs.
- Author external IDs (OpenAlex A-ids) → entity IDs through the same ID-map mechanism (`"oa:A" + n`).

## 12. Suggest (`suggest/{prefix}.bin`, kind 12)
**Not used yet:** the builder writes these files (papers only), but the web app has no autocomplete.

Partitioned by the first 2 normalised characters (≈ 260 files, merging rare prefixes). Entries are sorted by weight descending, ties by label: `(label string, kind u8 [paper|author|topic|venue], ref u32, weight u16)`. Up to 2,000 per file; the payload is raw-deflated. The browser filters by the full typed prefix.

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
  vec           TEXT,                           -- base64 float16 LE, 1,024 values; NULL = not embedded yet (ADR-040)
  embed_model   TEXT,
  source        TEXT NOT NULL,                  -- arxiv|openalex
  source_updated_at TEXT NOT NULL,
  ingested_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE UNIQUE INDEX ux_delta_doi   ON delta_papers(doi)      WHERE doi IS NOT NULL;
CREATE UNIQUE INDEX ux_delta_arxiv ON delta_papers(arxiv_id) WHERE arxiv_id IS NOT NULL;
CREATE INDEX ix_delta_embed ON delta_papers(id) WHERE vec IS NULL;

CREATE VIRTUAL TABLE delta_fts USING fts5(
  title, abstract, authors,
  content='delta_papers', content_rowid='id',
  tokenize='porter unicode61 remove_diacritics 2'
);
-- kept in sync by explicit statements in the ingest code (same batch), not triggers.
-- Every delta_fts column must exist by name in delta_papers: remote D1 rejects every MATCH otherwise
-- (spike 03; enforced by a schema test).

-- Sign codes of embedded delta papers, one row per 1,024 provisional ids (ADR-022, ADR-040).
-- recs: 176-character records, base64 of u32 LE (id - 2^31) + 128 code bytes, appended with ||.
CREATE TABLE delta_vec_pack (
  chunk INTEGER PRIMARY KEY,
  n     INTEGER NOT NULL,
  model TEXT NOT NULL,
  recs  TEXT NOT NULL
);

CREATE TABLE ingest_state (source TEXT PRIMARY KEY, watermark TEXT NOT NULL, cursor TEXT, updated_at TEXT NOT NULL);
CREATE TABLE retractions (doi TEXT PRIMARY KEY, kind TEXT NOT NULL, notice_date TEXT, updated_at TEXT NOT NULL);
CREATE TABLE compaction_log (index_version INTEGER PRIMARY KEY, max_delta_id INTEGER NOT NULL, deployed_at TEXT NOT NULL);
-- delta counters, kept by the ingest in the same batch as its writes (migration 0004, ADR-022)
CREATE TABLE delta_stats (k TEXT PRIMARY KEY, v INTEGER NOT NULL) WITHOUT ROWID;
-- query-embedding cache (migration 0003, ADR-028): f16 vectors, 2-day TTL, pruned on write
CREATE TABLE query_embed_cache (key TEXT PRIMARY KEY, vec BLOB NOT NULL, created INTEGER NOT NULL) WITHOUT ROWID;
CREATE INDEX ix_query_embed_created ON query_embed_cache(created);

-- ===== users (planned: these tables exist but nothing uses them yet) =====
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
-- unused: Deep Search keeps its state in the page (ADR-043)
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
| `BudgetDO` (singleton `"global"`) | `spend(day, bucket, used)`, `nonces(n, exp)`, `rates(subject, until, n)` | Atomic reserve/reconcile. Expired nonces and windows are purged by an alarm, old days on the first charge of a new day. |

## 15. Size and write-budget math (summary)
| Item | Estimate | Budget |
|---|---|---|
| Index size | ~1.9 GB / ~14k files (sample: 166 MB / 2,546 files, measured) | ≤ 19k files, ≤ 20 MiB/file |
| Worker reads per search | ≤ 22 files, ≤ 1.6 MB, ≤ 2 waves | 50 subrequests, ~1.5–2 ms CPU/MB |
| Worker hot set | ~15 MB per isolate at 1M papers, loaded in stages | 128 MB isolate memory |
| D1 delta (1 week, ~10k papers) | ~10k rows + ~10k FTS rows ≈ 20–40 MB | 5 GB, 100k writes/day |
| D1 user data | < 50 MB | — |
| DO storage | < 100 MB | 5 GB |
