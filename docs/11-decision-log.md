# 11 — Architecture Decision Records

## Template
```
## ADR-NNN: Title
- Status: Proposed | Accepted | Superseded by ADR-XXX | Rejected
- Date: YYYY-MM-DD
- Context: forces, constraints, evidence
- Decision: what we do
- Alternatives: what we considered and why not
- Consequences: positive, negative, follow-ups
```

## Index
| ADR | Title | Status |
|---|---|---|
| 001 | OpenAlex backbone + arXiv freshness | Accepted |
| 002 | Hash-sharded D1 with co-located edges | Superseded by 014 (kept in [14](14-appendix-scale-up-variant.md)) |
| 003 | Lexical retrieval on SQLite FTS5 | Superseded by 014 (FTS5 used only for the delta) |
| 004 | Query-side embedder must run on Workers AI | Accepted |
| 005 | GBDT LambdaRank evaluated inside the Worker | Accepted |
| 006 | Offline batch tier for corpus-scale computation | Accepted (amended by 017) |
| 007 | Deep Search on Workflows + DO | Superseded by 015 |
| 008 | RRF for first-stage fusion | Accepted |
| 009 | Embedder choice | Proposed (decided by the Phase-2 bake-off) |
| 010 | OLTP/OLAP split via Pipelines + Iceberg | Superseded by 018 |
| 011 | GROBID in Containers | Superseded by 017 (GROBID runs offline) |
| 012 | Rejected: ColBERT, SPLADE, binary-only vectors without rescoring | Accepted |
| 013 | Fine-tuning only for the paper→paper index | Accepted |
| 014 | **Zero-cost: custom static index served as Workers static assets** | Accepted |
| 015 | Deep Search as a Durable Object state machine | Accepted |
| 016 | GitHub OAuth + Atom feeds instead of email | Accepted |
| 017 | Free external compute (GitHub Actions, Kaggle) + embedding parity gate | Amended by 023 |
| 018 | Durable data on Hugging Face, no R2; events aggregated in DOs | Accepted |
| 019 | Stable external paper keys in user data | Accepted |
| 020 | TypeScript index builder shares the tokenizer and format code with the runtime | Accepted |
| 021 | Doc store: per-record compression instead of whole-block gzip | Accepted |
| 022 | Delta segment: D1 read budget (packed vectors, match guard, edge cache) and FTS column fix | Accepted |
| 023 | One-time GPU work on the developer PC instead of Kaggle | Accepted |

---

## ADR-001: OpenAlex backbone + arXiv freshness
- **Status:** Accepted
- **Context:** We need open metadata, references, topics and authors at the scale of millions of papers.
- **Decision:** The OpenAlex snapshot (CC0) is read in place from S3 for the bootstrap. arXiv OAI-PMH and OpenAlex API deltas run daily. Crossref Retraction Watch provides integrity flags.
- **Consequences:** Abstracts must be reconstructed (licensing policy in [05](05-data-pipeline.md) §9). Author disambiguation is inherited from OpenAlex.

## ADR-004: Query-side embedder must run on Workers AI
- **Status:** Accepted
- **Decision:** The document vectors use a model that is available both on Workers AI (query time) and as open weights (bulk embedding on the local GPU, ADR-023), gated by a parity check.
- **Consequences:** A model change means re-embedding plus an index rebuild (the weekly pipeline supports this).

## ADR-005: GBDT LambdaRank evaluated inside the Worker
- **Status:** Accepted
- **Decision:** LightGBM is trained offline, flattened to typed arrays (`model/ltr.bin`), and evaluated in TypeScript. Size is capped at 120 trees, depth 6, for the CPU budget.
- **Consequences:** Feature parity tests between Python and TS are mandatory.

## ADR-006: Offline batch tier for corpus-scale computation
- **Status:** Accepted (amended by 017)
- **Decision:** Graph metrics, neighbours, LTR training and index builds run offline from pinned inputs.

## ADR-008: RRF for first-stage fusion
- **Status:** Accepted
- **Decision:** Weighted RRF (k = 60) with per-query-class weights. Ranks and raw scores go on to the LTR as features.

## ADR-009: Embedder choice
- **Status:** Proposed
- **Context:** Candidates are `bge-m3`, `qwen3-embedding-0.6b` and `embeddinggemma-300m`.
- **Decision:** Pending the bake-off ([08](08-evaluation-plan.md) §5). Default `bge-m3` until then.

## ADR-012: Rejected techniques
- **Status:** Accepted
- ColBERT/PLAID (multi-vector storage is an order of magnitude larger and needs a custom engine), SPLADE (small gain on scientific BEIR, needs learned expansion at query time), binary vectors without rescoring (large quality loss), zero-shot LLM relation extraction (RE F1 ≈ 10% vs 54% fine-tuned). Evidence in [12](12-advanced-techniques.md).

## ADR-013: Fine-tuning only for the paper→paper index
- **Status:** Accepted
- **Decision:** A SciNCL-style citation-contrastive fine-tune is allowed only for "similar papers" vectors (computed offline, no query-time model). The query-side model stays on Workers AI (ADR-004).

## ADR-014: Zero-cost — custom static index served as Workers static assets
- **Status:** Accepted · 2026-12-22
- **Context:** Hard $0 budget. Workers Free: D1 allows 100k rows written/day (no bulk load), Vectorize Free holds ~4.9k 1024-d vectors, and the Worker gets 10 ms CPU. Static assets are free and unlimited (20k files × 25 MiB).
- **Decision:** Build the whole index offline as immutable binary segments ([04](04-storage-and-index-format.md)): impact-ordered inverted index, IVF with binary + int8 vectors, columnar attributes, doc store, CSR graph. Ship it as static assets, versioned with the Worker. Mutable data goes to D1 (a delta segment + users).
- **Alternatives:** D1 FTS5 shards + Vectorize (needs Workers Paid, see [14](14-appendix-scale-up-variant.md)). R2-hosted index (needs a payment method, Class B op limits). Cloudflare AI Search (500k-file cap with keyword search).
- **Consequences:** + $0, global IDF, atomic versioned deploys, deep DB-engineering content. − Corpus capped at ~1.2M by file count. We own the index code (mitigated by specs, golden tests and fuzzing).

## ADR-015: Deep Search as a Durable Object state machine
- **Status:** Accepted
- **Context:** Workflows availability and limits on Free are uncertain, and a run must survive many slow LLM calls without using Worker CPU.
- **Decision:** One `DeepSearchDO` per run. Each state executes in a short alarm-triggered invocation. Progress goes over a hibernatable WebSocket. Neurons are reserved through BudgetDO. BYOK runs bypass the shared budget.
- **Consequences:** We implement retry/backoff ourselves (a small, tested state machine).

## ADR-016: GitHub OAuth + Atom feeds instead of email
- **Status:** Accepted
- **Context:** Sending email isn't free. Magic links need email.
- **Decision:** GitHub OAuth (state + PKCE) for login. Saved-search alerts are token-addressed Atom feeds.
- **Consequences:** Users need a GitHub account to sign in. Search works anonymously.

## ADR-017: Free external compute + embedding parity gate
- **Status:** Amended by ADR-023 (Kaggle replaced by the local GPU)
- **Decision:** Bulk embedding and LLM judging run on Kaggle GPUs. Builds, compaction, CI and the canary run on GitHub Actions (public repo). GROBID (optional) runs offline. Deployment is blocked unless the Kaggle ↔ Workers AI embedding parity is mean cosine ≥ 0.99.
- **Consequences:** Pipelines must be resumable and checkpointed (Kaggle session limits, Actions 6-hour jobs).

## ADR-018: Durable data on Hugging Face, no R2; events aggregated in DOs
- **Status:** Accepted
- **Context:** R2 may require a payment method on file. The lakehouse services aren't needed at our scale.
- **Decision:** The corpus Parquet and vectors are versioned on HF Datasets (private repo for reconstructed abstracts). Built index archives are also on HF. Search and click events are aggregated in `EventDO` (no raw logs) and pulled weekly for offline DuckDB analysis.
- **Consequences:** Reproducibility comes from HF revisions. The OLTP/OLAP split is preserved, just done offline.

## ADR-019: Stable external paper keys in user data
- **Status:** Accepted
- **Decision:** User tables store `paper_key` (`oa:W…`, `arxiv:…`, `doi:…`). Internal doc IDs are re-assigned each compaction (topic-clustered order) and never leave the index.

## ADR-020: TypeScript index builder
- **Status:** Accepted
- **Decision:** Python does data and ML work and outputs Parquet/NumPy. The TS builder writes all binary files using the same `@rpde/tokenizer` and `@rpde/index-format` packages the Worker and browser use.
- **Consequences:** No cross-language tokenisation or format skew. Builder performance is verified in Phase 1 (the fallback is worker_threads parallelism).

## ADR-021: Doc store per-record compression
- **Status:** Accepted · 2026-12-22
- **Context:** [Spike 01](spikes/spike-01-cpu.md): a search's snippet step touches about 4 doc blocks. Gunzipping whole 512-doc blocks costs ~6–8 ms CPU, most of the 10 ms budget.
- **Decision:** Raw-deflate each record individually, with the block holding an offset table. Readers inflate only the records they need (~0.2 ms for 20).
- **Alternatives:** smaller blocks (would blow the 20k file budget), uncompressed blocks (~2.5× bytes, too big for the asset budget), a zstd shared dictionary (no native zstd in Workers).
- **Consequences:** about +20% doc-store bytes (synthetic estimate; measure on real abstracts in Phase 1).

## ADR-022: Delta segment read budget and FTS5 column naming
- **Status:** Accepted · 2026-12-22
- **Context:** [Spike 03](spikes/spike-03-d1-fts5.md) on remote D1 found two problems. (1) Every MATCH failed with `no such column: T.authors`: an external-content FTS5 table reads its columns from the content table by name, and `delta_papers` only had `authors_json`. Local workerd did not fail, so the tests missed it. (2) D1 bills every row a query touches. The planned per-query scan of `delta_papers.vec_bin` (~10k rows) would cap the engine at ~500 searches/day under the 5M rows-read limit.
- **Decision:** Add `delta_papers.authors` (migration 0002, plus a schema test that every FTS column exists in the content table). Store delta binary codes packed in `delta_vec_pack` (1–2 rows per search). Guard delta lexical with a match estimate from base statistics, cache delta results at the edge, and meter `rows_read`. Target ≤ 60 rows read per search.
- **Alternatives:** contentless FTS5 (no `highlight()`/`snippet()` for delta papers), caching vectors in isolate memory (each new isolate re-reads ~10k rows; isolate count is not under our control), Workers KV for vectors (free KV allows only 1k writes/day, enough, but adds a second store to keep consistent).
- **Consequences:** the daily cron gains a pack-rebuild step (a few row writes). Very common query terms do not search the delta lexically; delta dense still covers them.

## ADR-023: One-time GPU work on the developer PC instead of Kaggle
- **Status:** Accepted · 2026-12-22 · amends ADR-017
- **Context:** Workers Free cannot run an embedding model (10 ms CPU), and embedding the ~1M-paper bootstrap corpus through Workers AI would take ~300k neurons, about 30 days of the entire 10k/day free allowance. ADR-017 planned Kaggle's free GPU for this, which needs another account. The developer PC has an RTX 4060 (8 GB VRAM).
- **Decision:** Bulk embedding (once), LLM relevance judging and optional fine-tuning run on the developer PC as resumable `rpde_pipeline` CLI jobs. Everything users touch stays on Cloudflare. The parity gate is unchanged: local vs Workers AI embeddings must reach mean cosine ≥ 0.99.
- **Alternatives:** Kaggle notebooks (extra account, session limits), drip-embedding via Workers AI (~5–6 weeks, starves search of neurons; kept as the fallback if parity fails).
- **Consequences:** No Kaggle account. 7–8B judge models run 4-bit quantised to fit 8 GB. Re-embedding (model change) is a local job of ~1–2 h.

### Superseded records (summary)
- **ADR-002 / 003** (D1 shards + FTS5 for the base corpus), **007** (Workflows), **010** (Pipelines + Iceberg on R2), **011** (GROBID on Containers): valid for the paid variant, documented in [14](14-appendix-scale-up-variant.md).
