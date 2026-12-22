# 05 — Data Pipeline: Sourcing, Processing, Index Build, Freshness

All batch work runs on **free compute**: the developer's PC (RTX 4060 GPU) and GitHub Actions (public repo). Durable intermediate data lives in **Hugging Face Datasets**, versioned by git revision. The only Cloudflare-side ingestion is the small daily delta.

```mermaid
flowchart TB
  subgraph Bootstrap["One-time bootstrap (developer PC)"]
    S1[Select corpus\nDuckDB over OpenAlex S3 Parquet] --> S2[Normalise\nabstracts, cleaning, lang]
    S2 --> S3[Entity resolution\nDOI / arXiv / fuzzy title]
    S3 --> S4[(HF: corpus.parquet @rev)]
    S4 --> S5[Embed on local GPU\n+ parity check]
    S5 --> S6[(HF: vectors.parquet fp16 @rev)]
  end
  subgraph Weekly["Weekly compaction (GitHub Actions)"]
    W1[Export D1 delta] --> W2[Merge into corpus\n+ vectors]
    W2 --> W3[Graph metrics\nPageRank, CiteRank, sim]
    W3 --> W4[Index build - TS\n/idx/vN+1]
    W4 --> W5[Validate + recall check]
    W5 --> W6[Eval gate]
    W6 --> W7[wrangler deploy]
    W7 --> W8[Purge compacted delta]
    W2 --> W9[(HF: new revision)]
  end
  subgraph Daily["Daily (Worker cron)"]
    D1x[arXiv OAI-PMH + OpenAlex delta\n+ Retraction Watch] --> D2[normalise + dedup via idmap]
    D2 --> D3[(D1 delta_papers + FTS5)]
    D3 --> D4[Workers AI embed ~450 neurons]
  end
  S4 --> W2
  S6 --> W2
  D3 --> W1
```

## 1. Sources

| Source | Use | Access (free) | Licence / terms |
|---|---|---|---|
| **OpenAlex snapshot** | Backbone: works, references, topics, authors, venues | Public S3 bucket, no sign-in. Read Parquet in place with DuckDB `httpfs`. | CC0. **No plaintext abstracts** (inverted index only). See §9. |
| **OpenAlex API** | Daily deltas (`from_updated_date`) | API key, free daily budget | CC0 |
| **arXiv OAI-PMH** (`export.arxiv.org`) | New CS preprints daily, abstracts | Free, rate-limited (honour `Retry-After`) | Metadata CC0 |
| **arXiv metadata (OAI-PMH bulk harvest)** | Bootstrap abstracts for arXiv papers | Free, no account; resumable harvest (~1 day at the polite rate) | CC0 metadata |
| **Crossref Retraction Watch** | Retraction flags | Daily CSV (GitLab) / REST | Open, attribution requested |
| **Semantic Scholar datasets** (optional) | Citation contexts and intents | Free API key | Attribution, licence check per dataset |

## 2. Corpus selection (bootstrap)
Target: **~1M CS papers**, sized with an OpenAlex `group_by` count first.

```sql
-- pipeline/sql/select_corpus.sql   (DuckDB; reads only required columns via Parquet pushdown)
INSTALL httpfs; LOAD httpfs; SET s3_region='us-east-1';
CREATE TABLE corpus_raw AS
SELECT id, doi, title, publication_year, publication_date, type, language,
       ids.arxiv AS arxiv_raw, primary_topic, topics, authorships,
       primary_location.source.id AS venue_id, primary_location.source.display_name AS venue_name,
       open_access, abstract_inverted_index, referenced_works, cited_by_count, counts_by_year,
       is_retracted, updated_date
FROM read_parquet('s3://openalex/data/works/**/*.parquet', union_by_name = true)
WHERE primary_topic.field.id = 'https://openalex.org/fields/17'      -- Computer Science (verify id)
  AND publication_year >= 2000
  AND type IN ('article','preprint','proceedings-article')
  AND title IS NOT NULL
  AND (abstract_inverted_index IS NOT NULL OR cited_by_count >= 5);
```
**Ranking cut to ~1M:** keep all papers from the last 3 years plus all arXiv papers, then fill by `cited_by_count` descending within (year, subfield) strata. This prevents old, highly cited papers from crowding out recent ones. The cut rule is recorded in the dataset card.

> Run on the developer PC. Scanning only the needed columns keeps transfer and memory bounded. Measure it in Phase 0, and if it is too slow, pre-filter by `updated_date` partitions or use the OpenAlex API with `cursor` paging.

## 3. Normalisation
- **Abstracts:** use the arXiv abstract when an arXiv ID exists (CC0). Otherwise reconstruct from the OpenAlex inverted index ([01](01-research-report.md) §4). Strip HTML/JATS, collapse whitespace, and drop boilerplate (publisher copyright, "This article has been retracted").
- **Language:** fastText `lid.176`. Keep English for v1 and record `lang`.
- **Titles:** NFC, strip trailing periods and HTML entities.
- **Authors:** keep OpenAlex author IDs (already disambiguated) plus display names. The first 10 are stored per paper.
- **Retractions:** join the Retraction Watch DOIs and set `flags.retracted`.

## 4. Entity resolution (paper deduplication)
- **Blocking:** exact DOI · exact arXiv ID (version stripped) · `norm_title_key` (first 60 alphanumeric chars of the lowercased, accent-free title) + first-author surname.
- **Matching:** title 3-shingle Jaccard ≥ 0.90 ∧ |Δyear| ≤ 2 ∧ (same first author ∨ ≥ 50% surname overlap).
- **Clustering:** union-find over matched pairs. Canonical = the published version (venue + DOI), else the most cited. Merge reference sets, and redirect citations to the canonical paper.
- **Aliases:** all member IDs go into the ID map (§4 of [04](04-storage-and-index-format.md)), so any identifier resolves.
- **Quality:** a hand-labelled 300-pair set. Report precision and recall ([08](08-evaluation-plan.md)).

## 5. Embeddings
| Step | Detail |
|---|---|
| Model | Bake-off winner among models that exist **both** on Workers AI **and** as open weights: `bge-m3` (default), `qwen3-embedding-0.6b`, `embeddinggemma-300m` ([08](08-evaluation-plan.md) §5) |
| Input | `"{title}. {abstract}"`, truncated to 512 tokens. Query side: the model's query instruction, if any. |
| Bulk run | Once, on the developer PC's RTX 4060 (`uv run rpde embed`, sentence-transformers, fp16, batch size 64, ≤ 8 GB VRAM), checkpointing every 50k rows so it can resume. Estimated 1–2 h for 1M papers; measured in spike 5. |
| **Parity check (gate)** | 1,000 random papers embedded on both the local GPU and Workers AI. Require **mean cosine ≥ 0.99 and min ≥ 0.97**. If it fails: fix tokenisation/pooling/normalisation, else fall back to drip-embedding on Workers AI (≈ 27 days of the free quota for 1M papers, run by cron). |
| Storage | `vectors.parquet` (doc key, fp16[1024]) on HF |
| Daily | New papers embedded via Workers AI in the cron (~1.5k/day ≈ 450 neurons) |

## 6. Graph and derived features (Python, SciPy)
| Feature | Method |
|---|---|
| In-corpus edges | `referenced_works` ∩ corpus, merge redirects applied. Drop self-loops and edges where the citing paper is > 1 year older than the cited one. |
| PageRank | Power iteration, d = 0.5 (shallow citation chains), tolerance 1e-9 |
| CiteRank | Teleport ∝ exp(−age/τ). Start with α = 0.5, τ = 2.6 y, then tune τ ∈ {1, 2, 2.6, 4, 8} against LTR nDCG. |
| Age-normalised citation percentile | percentile of `cited_by_count` within (year, field) |
| Citation velocity | citations in the last 2 years (`counts_by_year`) |
| Co-citation / coupling | Sparse `AᵀA` / `AAᵀ` with IDF down-weighting of hubs, cosine-normalised, top-k per row in 20k-row chunks |
| `similar` (top-20) | `w_e·emb_sim + w_c·cocite + w_b·coupling`, weights fit by logistic regression on held-out citation prediction. Embedding top-k from faiss (exact inner product on GPU or IVF on CPU). |
| Venue prior | Smoothed mean `cite_pctl_age` of the venue's papers |
| Author entities | h-index (in corpus), top papers, co-authors, topics |
| Topic stats | papers/year per topic, 3-year CAGR, rising papers (velocity) |

## 7. Index build (`tools/index-builder`, Node 22, TypeScript)
```
rpde-build --corpus hf://…/corpus.parquet@rev --vectors hf://…/vectors.parquet@rev \
           --features ./out/features.parquet --ltr ./out/ltr.json \
           --out ./apps/worker/public/idx/v13 --version 13
```
Stages (each emits counters to `build-report.json`):
1. **Assign doc IDs** in topic-clustered order: sort by (subfield, cluster, year desc).
2. **Doc store** blocks, then **column** chunks.
3. **Tokenise** (`@rpde/tokenizer`), compute global stats (N, df, avgdl per field), **impacts**, quantisation scale.
4. **Bigram selection** (df ≥ 10), **dictionary** (front-coded blocks + root), **postings packs**, **pruned long lists**.
5. **Vectors:** PCA/MRL projection fit (faiss, run in the Python step) → balanced spherical k-means (K = 4,096) → binary codes + int8 → cluster files.
6. **Graph blocks** (OUT/IN/SIM), **ID map**, **entities**, **suggest**, **LTR model** (flattened).
7. **Validation (hard gates):**
   - file count ≤ 19,000 and max file ≤ 20 MiB
   - every file's checksum and header verified by re-reading with the **production reader code**
   - ANN Recall@100 ≥ 0.93 vs exact search on 1,000 dev queries
   - lexical golden queries return their expected top doc
   - round-trip test: 10k random docs decode identically to the source rows
   - `Σ OUT edges == Σ IN edges`
8. Write `manifest.json` (stats, recall, hashes).

## 8. Freshness

### 8.1 Daily delta (Worker cron, 02:00 UTC)
Implemented as **resumable chunks**: each cron invocation processes ≤ 200 records, persists the cursor in `ingest_state` and, if more remain, schedules a continuation through a DO alarm. This keeps each invocation within 10 ms CPU, since network I/O does not count.
1. `arxiv`: OAI-PMH `ListRecords&metadataPrefix=arXiv&set=cs&from={watermark}` (plus stat.ML). Follow `resumptionToken`.
2. `openalex`: `/works?filter=from_updated_date:{watermark},primary_topic.field.id:17&cursor=*&per-page=200`.
3. Normalise → resolve against the ID map of the active index (already in base → skip, or update the retraction flag only) → upsert `delta_papers` (idempotent: unique DOI/arXiv + `source_updated_at` guard) → insert `delta_fts`.
4. Embed papers with `vec_bin IS NULL` via Workers AI in batches (budget bucket `embed_delta`).
5. `retractions`: download the Retraction Watch CSV diff and upsert `retractions`. Base papers get flagged at the next compaction, and the Worker overlays the flags at query time until then.

Write budget: ~1.5k papers × (1 row + 1 FTS row) + small state ≈ 3–5k rows/day (limit 100k).

### 8.2 Weekly compaction (`.github/workflows/compaction.yml`, Sunday 03:00 UTC + manual)
```yaml
jobs:
  compact:
    runs-on: ubuntu-latest
    timeout-minutes: 300
    steps:
      - checkout; setup pnpm + node 22; setup uv + python 3.12
      - name: Export delta          # wrangler d1 execute --json (read-only) → delta.parquet
      - name: Pull corpus + vectors # huggingface-cli download …@main
      - name: Merge + dedup         # uv run pipeline merge
      - name: Features + graph      # uv run pipeline graph && uv run pipeline features
      - name: Build index           # pnpm --filter index-builder build -- --version $NEXT
      - name: Validate              # hard gates (§7.7)
      - name: Eval gate             # uv run pipeline eval --suite fast --baseline prod
      - name: Deploy                # wrangler deploy (assets + worker, atomic)
      - name: Smoke test            # canary queries against production
      - name: Purge delta           # DELETE FROM delta_papers WHERE id <= :max_compacted
      - name: Push HF revision      # corpus + vectors + build-report
```
- **Ordering guarantees:** the purge happens only after the deploy and smoke tests succeed. On failure nothing is purged, and the delta keeps serving.
- **Rollback:** `wrangler rollback` to the previous version restores the old index, and the delta rows are still present until the next successful compaction.
- **Secrets:** `CLOUDFLARE_API_TOKEN` (scoped: Workers deploy + D1 edit for one database), `HF_TOKEN`. Both are GitHub Actions secrets, with environment protection on `production`.

## 9. Licensing and data governance
- **Abstract redistribution:** OpenAlex deliberately does not ship plaintext abstracts. Our policy:
  1. arXiv abstracts (CC0) are displayed and indexed.
  2. For non-arXiv papers, the abstract is **indexed** (used to build the search index) and **displayed with a link to the source**. The **HF dataset holding reconstructed abstracts is private**, and the public dataset contains IDs, metadata and vectors only.
  3. A config flag `PUBLIC_ABSTRACTS=arxiv_only` can remove non-arXiv abstracts from the doc store if required.
- **Attribution page** (`/about/data`): OpenAlex (CC0, citation), arXiv, Crossref/Retraction Watch (citation requested), Semantic Scholar (if used).
- **Lineage:** every built index records the HF revisions of its inputs and the git SHA in `manifest.json`.
- **PII:** none in the corpus beyond public author names. User data lives only in D1 (§13 of [04](04-storage-and-index-format.md)).

## 10. Data quality gates (block deploy)
| Check | Threshold |
|---|---|
| % docs with abstract | ≥ 85% |
| Duplicate DOI/arXiv across docs | 0 |
| ANN recall@100 | ≥ 0.93 |
| Edge symmetry | exact |
| Canary Recall@20 vs previous version | drop ≤ 2 points |
| Retraction flags applied | count matches `retractions` ∩ corpus |
