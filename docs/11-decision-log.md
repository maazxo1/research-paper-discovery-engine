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
| 009 | Embedder choice | Accepted: Qwen3-Embedding-0.6B (decided by ADR-030) |
| 010 | OLTP/OLAP split via Pipelines + Iceberg | Superseded by 018 |
| 011 | GROBID in Containers | Superseded by 017 (GROBID runs offline) |
| 012 | Rejected: ColBERT, SPLADE, binary-only vectors without rescoring | Accepted |
| 013 | Fine-tuning only for the paper→paper index | Accepted |
| 014 | **Zero-cost: custom static index served as Workers static assets** | Accepted |
| 015 | Deep Search as a Durable Object state machine | Accepted |
| 016 | GitHub OAuth + Atom feeds instead of email | Accepted |
| 017 | Free external compute (GitHub Actions, Kaggle) + embedding parity gate | Amended by 023 |
| 018 | Durable data on Hugging Face, no R2; events aggregated in DOs | Accepted; storage amended by 042 |
| 019 | Stable external paper keys in user data | Accepted |
| 020 | TypeScript index builder shares the tokenizer and format code with the runtime | Accepted |
| 021 | Doc store: per-record compression instead of whole-block gzip | Accepted |
| 022 | Delta segment: D1 read budget (packed vectors, match guard, edge cache) and FTS column fix | Accepted |
| 023 | One-time GPU work on the developer PC instead of Kaggle | Accepted |
| 024 | Two-step OpenAlex bootstrap: select on S3 light columns, fetch records via the API | Accepted |
| 025 | Index format v2: hashed packs, hot set, browser-side display data, two-step search | Accepted |
| 026 | Analyzer: Lucene-style English + own Snowball English port | Accepted |
| 027 | IVF layout: full-dimension probing, sign codes only, 10@100 gate | Accepted (amends 025) |
| 028 | No Cache API on workers.dev: query embeddings cached in isolate memory and D1 | Accepted |
| 029 | Query terms: words before bigrams; no cluster diversification | Accepted |
| 030 | Embedder: Qwen3-Embedding-0.6B, pinned query instruction, model-checked index | Accepted (decides 009) |
| 031 | Split search: retrieval in the browser, embedding and ranking in the Worker | Accepted |
| 032 | Graph features: PageRank d = 0.5, CiteRank, learned similar-paper blend, bounded citation map | Accepted |
| 033 | Adaptive rerank: browser-sent texts under an HMAC token; rerank degrades before dense retrieval | Accepted |
| 034 | Learned ranker: popularity-balanced CitCtx training; ships only if it beats fusion on judged queries | Accepted |
| 035 | LTR on judged generated queries ships | Accepted |
| 036 | Streaming index builder: indexing blocked by term hash | Accepted |
| 037 | Vector clustering reads a memory map in blocks | Accepted |
| 038 | Graph features, similar papers and export are columnar and blocked | Accepted |
| 039 | The rerank blend weight is chosen on judged queries, and rerank ships only if it helps | Accepted |
| 040 | Daily new papers from arXiv's query API, one small step per cron run | Accepted |
| 041 | The weekly merge updates similar papers instead of rebuilding them | Accepted |
| 042 | The weekly merge appends to the corpus and keeps its state in private GitHub releases | Accepted |
| 043 | Deep Search runs in the browser | Proposed |
| 044 | Exact titles first; surnames recognised in plain queries | Accepted |
| 045 | Limits per visitor in two layers; strict security headers | Accepted |
| 046 | Papers over 1,024 tokens are embedded at full length | Accepted |
| 047 | A citation boost after the ranker | Boost rejected; the ranker retrained on 1M papers is accepted |
| 048 | The browser opens as many clusters as a search needs, up to 24 | Accepted |
| 049 | The Worker loads every paper's features at once | Accepted (loaded at start-up since 052) |
| 050 | Searches read only the ids of new papers, and new papers have their own switch | Accepted |
| 051 | The Worker warms its ranking code while it starts | Accepted (inputs replaced by 053) |
| 052 | The files every isolate needs are packed into the Worker | Accepted |
| 053 | The warm-up runs whole searches, on the real index | Accepted |
| 054 | Common words are looked up only in the new papers near the query | Accepted |
| 055 | The CPU pass rule follows Cloudflare's own, and versions are compared side by side | Accepted (comparison at 0% found unfair) |
| 056 | Daily new papers stay out of searches; they arrive with the weekly update | Accepted |
| 057 | Libraries live in the browser first; suggestions combine similar-paper lists | Accepted |
| 058 | How Deep Search earns its place: cached runs, gate against the reranked results | Accepted, test running |
| 059 | Ask mode's checker is tested on expert-labelled claims before Ask is built | Accepted, test pending |
| 060 | Live load test at a fixed rate; the query-vector limit is missed and stays | Accepted |
| 061 | The weekly merge fits GitHub's machine at 1M papers | Accepted |
| 062 | The D1 clean-up can be repeated; the index ships only files the app reads | Accepted |
| 063 | Excluded phrases in all their spellings, checked again on the page | Accepted |
| 064 | Page structure: a visible search box, a figure of real citations, labelled footer groups | Accepted |
| 065 | Second live trial: new page structure, saved papers and search fixes | Accepted, live |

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
- **Decision:** Qwen3-Embedding-0.6B, decided by the bake-off; see ADR-030. (Until then the default was `bge-m3`.)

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
- **Status:** Superseded by ADR-043 (2026-12-26), before it was built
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
- **Amendment (2026-12-23, Phase 1 step 1.0):** workerd supports `DecompressionStream("deflate-raw")` (test `apps/worker/test/runtime-capabilities.test.ts`), but per-record stream setup is slow: 25 records took 1.8 ms. fflate (MIT, pure JS) `inflateSync` into a buffer pre-sized from a stored uncompressed length took 0.11 ms, close to native zlib (0.085 ms). Readers therefore use fflate with pre-sized output, and the block container stores `raw_len` per record (doc 04 §5). Bench: `tools/bench/src/bench-inflate.ts`.

## ADR-022: Delta segment read budget and FTS5 column naming
- **Status:** Accepted · 2026-12-22
- **Context:** [Spike 03](spikes/spike-03-d1-fts5.md) on remote D1 found two problems. (1) Every MATCH failed with `no such column: T.authors`: an external-content FTS5 table reads its columns from the content table by name, and `delta_papers` only had `authors_json`. Local workerd did not fail, so the tests missed it. (2) D1 bills every row a query touches. The planned per-query scan of `delta_papers.vec_bin` (~10k rows) would cap the engine at ~500 searches/day under the 5M rows-read limit.
- **Decision:** Add `delta_papers.authors` (migration 0002, plus a schema test that every FTS column exists in the content table). Store delta binary codes packed in `delta_vec_pack` (1–2 rows per search). Guard delta lexical with a match estimate from base statistics, cache delta results at the edge, and meter `rows_read`. Target ≤ 60 rows read per search.
- **Alternatives:** contentless FTS5 (no `highlight()`/`snippet()` for delta papers), caching vectors in isolate memory (each new isolate re-reads ~10k rows; isolate count is not under our control), Workers KV for vectors (free KV allows only 1k writes/day, enough, but adds a second store to keep consistent).
- **Consequences:** the daily cron gains a pack-rebuild step (a few row writes). Very common query terms do not search the delta lexically; delta dense still covers them.

## ADR-023: One-time GPU work on the developer PC instead of Kaggle
- **Status:** Accepted · 2026-12-22 · amends ADR-017
- **Context:** Workers Free cannot run an embedding model (10 ms CPU), and embedding the ~1M-paper bootstrap corpus through Workers AI would take ~560k neurons (measured, spike 04), about 56 days of the entire 10k/day free allowance. ADR-017 planned Kaggle's free GPU for this, which needs another account. The developer PC has an RTX 4060 (8 GB VRAM).
- **Decision:** Bulk embedding (once), LLM relevance judging and optional fine-tuning run on the developer PC as resumable `rpde_pipeline` CLI jobs. Everything users touch stays on Cloudflare. The parity gate is unchanged: local vs Workers AI embeddings must reach mean cosine ≥ 0.99.
- **Alternatives:** Kaggle notebooks (extra account, session limits), drip-embedding via Workers AI (~560k neurons measured in spike 04: ~56 days of the entire free quota, months in practice; kept as the fallback if parity fails).
- **Consequences:** No Kaggle account. 7–8B judge models run 4-bit quantised to fit 8 GB. Re-embedding (model change) is a local job of ~3.3 h (measured in spike 05: 84 papers/s, parity min cosine 0.9997).

## ADR-024: Two-step OpenAlex bootstrap
- **Status:** Accepted · 2026-12-22
- **Context:** [Spike 06](spikes/spike-06-openalex.md) measured the works snapshot: 744 GB in 1,898 Parquet files. Light columns (id, year, type, topic, citations) total ~11 GB and scan at ~572k rows/s. The heavy columns we need (abstracts, authorships, references) total ~390 GB, and selected papers are spread over every row group, so column pruning cannot avoid most of it. The OpenAlex API is metered: $0.10/day without a key, $1/day with a free key (no payment method; over-limit requests are refused).
- **Decision:** Step A selects ~1M ids from the S3 snapshot reading only light columns. Step B fetches full records of the selected papers through the API (200 per request, ~8k requests), with a free OpenAlex key so it fits in one day.
- **Alternatives:** full S3 read of heavy columns (~390 GB download, ~9–17 h on a home connection), API-only selection (no global statistics for the stratified cut), no key (works, ~8 days).
- **Consequences:** one more free account (OpenAlex) is recommended but optional. The S3 path in the old SQL (`data/works/`) was wrong; the current layout is `data/parquet/works/`.

## ADR-025: Index read path redesign (format v2)
- **Status:** Accepted · 2026-12-23 (measured in spike 02b)
- **Context:** [Spike 02](spikes/spike-02-static-assets.md): asset reads count toward the 50-subrequest cap, `Range` is ignored, receiving data costs ~1.5–2 ms CPU per MB, and the v1 layout read ~12 MB in 44 files per search (Cloudflare-measured CPU p50 24 ms vs the 10 ms limit). Uncached read waves cost ~300–600 ms each.
- **Decision:** Format v2 ([04](04-storage-and-index-format.md) §2):
  1. **Hashed postings packs** (term → `xxhash64 mod n_packs`) carrying their own term directory and 8 KB impact-ordered heads, so there is no dictionary wave; ≤ 2 long-list tails in an optional second wave.
  2. **Cluster files** of ~62 KB (1024-bit codes + int8-128 vectors), `nprobe` 8. *(Vector layout amended by ADR-027: codes only, ~488 docs per file, full-dim probing.)*
  3. A **hot set** in isolate memory (projection, centroids, LTR model, 12-byte-per-doc feature store), loaded in stages so a cold isolate stays inside one request's budget.
  4. **Display data moves to the browser:** card store, doc store and graph are read directly by the SPA (free, HTTP-cached). Title features come from title bits in the postings.
  5. **Two-step search:** step 1 returns the LTR ranking; an optional `POST /v1/search/rerank` (separate invocation, HMAC token) reranks the top 25 on card text.
  6. Citation expansion runs only in Deep Search.
- **Evidence (spike 02b, dummy files of v2 sizes on Workers Free):** waves A + B (17 + 2 reads, ~1.3 MB) cost **4 ms CPU p50, 5 ms max**, down from 24 ms. A cold request loading 4 feature chunks plus the search reads costs 9–10 ms; loading all 16 costs 22–27 ms, hence the staged warm-up. Warm wall time is one ~400 ms uncached wave for most searches.
- **Alternatives:** fully client-side retrieval (no Worker CPU limit, but ~5 MB downloads per cold search on the user's device and an exposed ranking model), fewer and larger files (more bytes per read, worse CPU), D1 for postings (5M rows read/day), keeping the dictionary wave (one more ~400 ms uncached wave).
- **Consequences:** shorter rerank text (title + 300-char snippet) cuts neurons per rerank ~3× but may cost quality (ablation G vs G1 in [08](08-evaluation-plan.md)); prefix/wildcard lexical queries are not supported; NFR-2 (600 ms p95) applies to warm caches, cold latency is reported separately; the spike 02 harness re-runs on real files as a Phase 1 exit criterion.

## ADR-026: Analyzer: Lucene-style English analyzer with an own Snowball English port
- **Status:** Accepted · 2026-12-23
- **Context:** Lexical retrieval quality depends on the analyzer more than on any other single choice. Reference BM25 numbers on BEIR come from Anserini's English analyzer (Lucene's 33 stopwords + Porter stemming); Porter-family stemming beats no stemming by about +0.02–0.03 nDCG@10 in BEIR reproductions, and ML subword tokenizers (WordPiece) degrade English BM25 (Kamphuis et al. 2023, "Brewing BEIR"). The stemmer must run identically in Node, workerd and browsers, and be free.
- **Decision:** `@rpde/tokenizer`: a Lucene-style English analyzer (doc 04 §7.1) with a **TypeScript port of the current official Snowball English algorithm** (`english.sbl`), accepted only because it matches the official snowball-data vocabulary on **42,650 / 42,650** words in CI. Scientific-text rules on top: hyphen compounds indexed joined and as parts, decimals kept whole, all-caps and plural acronyms (`ROUGE`, `LLMs`), bigrams that never span stopwords or punctuation.
- **Alternatives:** npm `porter2` (implements an older Snowball revision: 57 vocabulary mismatches, e.g. `geologist`, `added`, `evening`); original Porter (1980; Snowball English is its documented successor); Krovetz / s-stemmer (mixed or weaker results; measured anyway in the Phase 2 tokenizer ablation); `Intl.Segmenter` (output depends on each runtime's ICU data); a WordPiece/SentencePiece tokenizer (hurts BM25; still used for embeddings, inside bge-m3).
- **Consequences:** we own ~400 lines of stemmer code, guarded by the official vocabulary test and a 200-abstract golden snapshot that forces a `TOKENIZER_VERSION` bump on any output change. Measured: ~760k words/s on the build path (1M papers ≈ 5 min), 0.006 ms p50 per query.

## ADR-027: IVF layout: full-dimension probing, sign codes only, 10@100 gate
- **Status:** Accepted · 2026-12-23 (measured on the 98,821-paper sample; amends ADR-025 item 2 and doc 04 §8 before any deployment)
- **Context:** The first sample build failed the ANN gate: Recall@100 = 0.55 against 0.93. A stage-by-stage diagnosis ([04](04-storage-and-index-format.md) §8.1) showed (a) the PCA-128 projection keeps only 67% of bge-m3's variance, so both probing and int8 rescoring in 128-d lose neighbours; (b) no compact code reproduces the exact top 100, because near-ties around rank 100 reorder under any 1- or 2-bit code, while the same codes keep 10@100 within 0.003 of exact rescoring; (c) on the 597 LitSearch text queries the first layout reached gold Recall@20 = 0.399 against 0.618 for exact dense search.
- **Decision:**
  1. Cluster with balanced spherical k-means on the **full** 1024-d vectors, ~488 docs per cluster.
  2. Probe with the float query against **full-dimension int8 centroids**. The projection file (kind 7) is retired.
  3. Cluster files hold **only the 1024-bit sign codes** (same ~62 KB per file, twice the docs). Candidates are scored **asymmetrically** (float query against the ±1 code, by per-byte lookup tables); the Hamming shortlist and int8-128 vectors are dropped.
  4. Probe the top 8 clusters, and up to 12 while wave A stays within 20 reads and 0.75 MB of cluster files.
  5. The build gate becomes **10@100 ≥ 0.80** on 1,000 held-out paper queries. 100@100 is reported, not gated.
- **Evidence:** 10@100 = **0.837**, 100@100 = 0.59 (8 probes). LitSearch gold R@20 = **0.475** with 8 probes and 0.502 with 12, up from 0.399; exact dense search is 0.618. Measured alternatives: 2-bit codes (+0.006 over 1-bit even without IVF), PCA-256 probing (worse than full-dim), more probes (+0.03 at 32, over the read budget).
- **Alternatives:** keeping the 0.93 Recall@100 gate (unreachable by any compact code); full-precision rescoring (1 KB per paper, ~8× the read budget); int8 vectors in D1 (500 MB per free database, 1 row read per candidate); an in-memory scan of compact codes (≥ 16 MB and several ms of CPU per query at 1M papers).
- **Consequences:**
  - The hot set gets bigger: centroids are ~2.1 MB at 1M papers (213 KB for the sample).
  - Probing costs ~2M int8 multiply-adds per query at 1M papers. That must be measured in Phase 3, with a two-level probe as the documented lever.
  - The index gets smaller: ~2,050 cluster files and ~128 MB at 1M, instead of 4,096 files and ~250 MB.
  - Dense candidate quality is the measured trade-off of the $0 read budget. ADR-025's dense numbers are superseded by these.
  - Format v2 is amended in place, which the freeze rule in doc 04 §3.1 allows before the first deployment.

## ADR-028: Query-embedding cache without the Cache API
- **Status:** Accepted · 2026-12-23
- **Context:** Doc 06 cached query embeddings and delta results with the Cache API. Cloudflare documents that Cache API operations on `*.workers.dev` deployments have no effect; a working cache needs a custom domain or route, which means buying a domain. That breaks the $0 rule (ADR-014).
- **Decision:** query embeddings are cached in two tiers: an isolate LRU (512 entries) and a D1 table `query_embed_cache` (f16 vectors, 2 KB, 2-day TTL, pruned on every ~50th write). Delta results are not cached; the ADR-022 match guard and a new empty-delta skip (`delta_stats`, one row, cached per isolate) keep D1 reads in budget.
- **Alternatives:** Workers KV (free plan allows 1,000 writes/day, far below the query rate); isolate memory only (lost on every isolate eviction, which we do not control); buying a domain (not $0).
- **Consequences:** a cache lookup costs 1 D1 row read and a miss 1 row write. At the `embed_query` cap (~22k model calls/day) that is ≤ 22k writes and ≤ ~88 MB stored, within D1 Free (100k writes/day shared with ingest; 500 MB per database). If a custom domain is ever added, the Cache API can sit in front of D1 with no other change.

## ADR-029: Query terms: words before bigrams; no cluster diversification
- **Status:** Accepted · 2026-12-23
- **Context:** The first LitSearch run (step 2.6, commit 727b111, [results](results/litsearch-sample.md)) found two served-path choices that cost quality. (1) The parser ranked every bigram above every plain word for the 12 lexical term slots, so long natural-language questions spent about half their slots on bigrams: production lexical reached R@20 0.444 while the same BM25F over all query terms reached 0.592, and bigrams themselves added nothing (T0 vs T1 not significant). (2) Cluster diversification of the first 20 lowered R@20 by 0.039 and nDCG@10 by 0.016 (p_Holm 0.042 and 0.002).
- **Decision:** (1) term slots go to explicit clauses (fielded, then `title:`), then every plain word (longest first, a proxy for IDF), then bigrams in the slots left. This restores the design intent, "most informative first": the bag of words is the BM25 query, and a bigram is only a phrase boost on documents that already match both words (doc 04 §7.1). (2) Diversification is removed from the served path; `diversify()` stays in `@rpde/search`.
- **Alternatives:** raising the 12-term cap (each term can cost a pack read, and the reads are shared with the dense probes: every LitSearch search already used all 22); keeping a lighter diversification (λ closer to 1): no metric we have rewards novelty, so there is no evidence for any λ.
- **Consequences:** LitSearch informed this change, so the numbers after it are not strictly held out. The report keeps the held-out baseline beside them, and the decisions will be re-checked on the CitCtx dev set (Phase 3). How the 20 wave-A reads are split between lexical packs and dense probes is open for the same reason: it needs a dev set, not the test set. So are the RRF weights by query class: after this change production lexical (R@20 0.549) is stronger than production dense (0.481), yet natural-language questions weight dense 2:1, and RRF no longer beats lexical alone on R@20 (−0.016, not significant).

## ADR-030: Embedder: Qwen3-Embedding-0.6B, pinned query instruction, model-checked index
- **Status:** Accepted · 2026-12-23 (decides ADR-009)
- **Context:** The bake-off ([08](08-evaluation-plan.md) §5, [results](results/embedder-bakeoff.md)) ran exact dense retrieval over the 98,821-paper sample for the 597 LitSearch queries. Qwen3-Embedding-0.6B reached R@20 0.692 / nDCG@10 0.471 against 0.613 / 0.391 for bge-m3 (+0.079 / +0.080, p_Holm 0.0002). Both are 1024-d, so the index size is unchanged, and both cost 1,075 neurons per million tokens. EmbeddingGemma-300m was not run: its weights are gated behind a Hugging Face licence. Qwen3 is instruction-aware on the query side only. Workers AI takes `queries` (instruction applied; default text = the model card's) or `documents`/`text` (none). Spike 05b ([report](spikes/spike-05b-qwen3-parity.md)) measured local ↔ Workers AI parity: papers mean cosine 0.99989 / min 0.9967, queries 0.99990 / 0.9995, top-10 agreement 98.7%.
- **Decision:**
  1. The embedder is Qwen3-Embedding-0.6B: papers without a prompt (local GPU in bulk, Workers AI `documents` for the delta), queries via Workers AI `queries`.
  2. The Worker **pins the instruction** (`QUERY_INSTRUCTION`) instead of relying on Workers AI's default, so a change of that default cannot move query vectors away from the paper vectors. The instruction is part of the query-cache key (ADR-028).
  3. The manifest records the vector space: `vector.model` (the Workers AI id), `dim` and `query_instruction`. The Worker uses the index's vectors only if all three equal its own (`embedderMatches`); otherwise the search answers lexically with `degraded: ["dense"]` and logs an error. The tokenizer check (ADR-026) refuses the whole index; this one disables only the part that would be wrong.
  4. The pipeline defines the embedder once (`EMBEDDER` in `embed.py`). Every cached vector matrix carries a tag (model, prompt, max length, dtype) and is reused only for an exact match; a pytest checks that the Worker's constants equal the pipeline's.
  5. The neuron reservation per query is an upper bound from the query length (instruction + ≤ 1 token per 2 characters), reconciled with the reported cost.
- **Alternatives:** keep bge-m3 (significantly worse on every metric); send queries as `text` with the instruction prepended by hand (measured identical, but it couples the Worker to the prompt template); trust the Workers AI default instruction (an upstream change would silently degrade dense search).
- **Consequences:** On the sample, production quick mode (C0) rises from R@20 0.533 / nDCG@10 0.370 to 0.632 / 0.442, and IVF 10@100 from 0.837 to 0.931 ([results](results/litsearch-sample.md)). A query costs ~0.031 neurons instead of ~0.018 (the instruction adds ~23 tokens), so the 400-neuron `embed_query` bucket covers ~8.5k–13k uncached queries a day instead of ~22k; new papers get slightly cheaper (231 vs 276 neurons per 1,000 sample papers; ~0.23 each). Local bulk embedding is slower (56 vs 128 papers/s on the RTX 4060: ~5 h for 1M papers, once). The bake-off used the LitSearch queries, so LitSearch numbers after the switch are not strictly held out; the report keeps the held-out baseline and says so, and the CitCtx dev set (Phase 3) re-checks the choice.

## ADR-031: Split search: retrieval in the browser, embedding and ranking in the Worker
- **Status:** Accepted · 2026-12-23 (amends ADR-025; Phase 2 exit)
- **Context:** The Phase 2 exit check failed on Cloudflare: Worker CPU p50 20 ms and p99 66–73 ms against the 10 ms Workers Free limit, and 156–197 of 400 sequential searches ended in error 1102 ([spike 08](spikes/spike-08-search-cpu-on-cloudflare.md)). Cloudflare tolerates occasional overruns per isolate but terminates isolates that exceed the limit consistently ([limits](https://developers.cloudflare.com/workers/platform/limits/)), and a fresh isolate then also pays the hot-set load, so failures cascade. Measured per stage on Cloudflare: receiving the ~1.2 MB of pack and cluster files costs ~5 ms, the lexical engine 11 ms and both engines 15 ms, because compute runs ~3× slower than on the dev PC and asset bytes cost ~3.5–4 ms per MB. A LitSearch sweep showed that server-side budget cuts lower nDCG@10 (0.442 → 0.404) and still land at ~10–12 ms. Static-asset requests, by contrast, are free, unlimited and never invoke the Worker (ADR-025), and the browser has no CPU limit. At 1M papers the lexical and dense work grows; the per-request limit does not.
- **Decision:** The web app runs retrieval itself; the Worker keeps only what needs secrets, bindings or the whole-corpus feature store.
  1. **Browser (retrieval).** `@rpde/search` `retrieve()` runs the lexical and dense engines over `/idx/v{N}/` files fetched with the browser's HTTP cache, with the same budgets as the evaluated production row (C0). The query is parsed in the browser with `@rpde/query-parser`. Navigational ids are resolved through the id map (`PaperReader`). With filters, the browser over-fetches (lexical top 1,000, dense top 400) because it has no feature store to filter during retrieval (post-filtering with oversampling).
  2. **`GET /v1/search/embed?q=`** returns the query vector as base64 little-endian float16 (2 KiB, the same precision as the D1 embedding cache, ADR-028), with the model, dimension and instruction so the browser can apply the ADR-030 vector-space check. It keeps the neuron budget, the caches and rate limits on the server. It runs in parallel with the lexical reads.
  3. **`POST /v1/search/rank?<search params>`** takes the candidate lists (`lex` ≤ 1,000, `dense` ≤ 400, `pins` ≤ 3 doc ids), the base document frequencies of the query terms (for the delta match guard) and the client's `degraded`/`partial` flags. It applies filters through the feature store, searches the D1 delta, fuses with RRF, sorts, computes facets and pages: the shape step of `GET /v1/search`, shared code. The response is the `GET /v1/search` response. Inputs are validated (sizes, id ranges, allowed flags); a client that sends wrong candidates only changes its own results.
  4. **`GET /v1/search` stays** for API clients and as the browser's fallback (engine error, no JavaScript). It runs retrieval on the server with a smaller, documented budget (`SERVER_BUDGET`) and is not covered by the CPU gate; its cost is measured and reported.
  5. **Progressive results.** When the query vector or the cluster reads are slow, the browser ranks the lexical list first and shows it, then re-ranks when the dense list arrives (`degraded: ["dense_pending"]` on the first answer). On fast connections there is one answer.
  6. **Caching.** Index files are immutable per `index_version`: `/idx/:version/*` is served with `Cache-Control: public, max-age=31536000, immutable` (`_headers`, [docs](https://developers.cloudflare.com/workers/static-assets/headers/)), `/idx/manifest.json` with a 60 s revalidating cache. A rebuilt index whose bytes differ MUST get a new `index_version`; site assembly refuses to deploy a known version with a different `sha256_tree` (`deployed-index.json` ledger).
  7. **Main thread first.** The engines run on the main thread (≈ 4–7 ms on a laptop). A Playwright check with 4× CPU throttling gates **script time per frame ≤ 50 ms**, measured with the Long Animation Frames API, which separates script (attributed to its source) from style, layout and paint. A plain long-task count was the first gate, but measurement showed it mixes in the rendering of the results page, which any design pays; rendering time is reported, not gated. The engines' scoring measured ~24 ms per frame at 4× CPU, so they stay on the main thread; if they exceed the budget they move to a Web Worker behind the same interface.
  8. **Smaller Worker bundle.** `zod` is replaced by `zod/mini` (functional, tree-shakeable API) in the manifest schema and the query-parameter parser, cutting bundle size and fresh-isolate start-up.
  9. **Hedged index reads in the browser.** The first gate run showed one search in 400 taking 26 s, all of it one stalled static-file read (embed and rank took 31 and 89 ms). Index files are immutable, so the browser's reads are hedged (Dean & Barroso, "The Tail at Scale", 2013): a second request starts if the first has not finished after 1.5 s, or at once after a network error or 5xx; the first to finish wins and the other is aborted; after 8 s the read fails and the search reports a partial result. At most two requests per file (`@rpde/index-access` `hedgedFetcher`, `BROWSER_HEDGE`). The Worker's own asset reads stay unhedged: they never leave Cloudflare.
  10. **No neurons for an unusable vector.** `/v1/search/embed` checks the deployed index's vector space first; if the index was built with another model (ADR-030) it answers `vector: null`, `degraded: ["dense"]` without calling Workers AI.
  11. **Progressive results page.** A first search spent ~40% of its bytes (~980 KB) on six 512-card blocks, fetched together, with the page waiting for all of them. The card block holding the top result is now read first and alone, and rows render as their block arrives (fixed-height placeholders). Rows are memoized, rendered from a deferred value, laid out lazily (`content-visibility: auto`), and a search yields to the main thread before it starts. Measured effects are in [results/split-search-live.md](results/split-search-live.md).
  12. **Deploys keep the previous bundles.** A page loaded before a deploy asks for hashed bundles the new deploy no longer has, and the SPA fallback answers with HTML, so the app cannot start (seen once in testing). Site assembly includes the hashed `/app` files of the two previous builds, and the page reloads once if its script fails to load.
- **Gate (Phase 2 exit, replaces "CPU p99 ≤ 9 ms on /v1/search"):** over 400 searches replayed through the browser engine, `/v1/search/embed` and `/v1/search/rank` CPU p99 ≤ 9 ms each and zero failed searches; LitSearch C0 unchanged; first search ≤ 1.5 s on a simulated 4G profile, repeat search ≤ 400 ms, and ≤ 50 ms of script in any frame with a 4× slowed CPU (Playwright). **Result: passed** ([Worker](results/cloudflare-exit-check.md), [browser](results/split-search-live.md)).
- **Alternatives:** server-side budget cuts (lower quality, still over the limit; spike 08); splitting one search across several Worker invocations (each gets its own 10 ms, but receiving bytes and the lexical merge do not split cleanly, and it multiplies requests against the 100k/day free quota); the whole pipeline in the browser including features (≈ 1.2 MB of feature chunks on the sample, ~12 MB at 1M: too much for a first search); Workers Paid (not $0).
- **Consequences:** Worker CPU per search drops to the embed and rank requests (expected ≈ 2–4 ms each). Two Worker requests per search instead of one: the free quota (100k requests/day) covers ~50k searches/day. A new search downloads ~1.2–1.5 MB into the browser (≈ 0.5–1 s on broadband, more on slow mobile), cached across searches. Search quality is unchanged: the same engines and budgets as the evaluated row. At 1M papers the browser needs the centroids (~2.1 MB); the two-level probe of doc 04 §8 (coarse groups, then per-group centroid files) is the Phase 3 plan for that.

## ADR-032: Graph features: PageRank d = 0.5, CiteRank, learned similar-paper blend, bounded citation map
- **Status:** Accepted · 2026-12-23 (Phase 3.4, 3.10, 3.11)
- **Context:** Doc 05 specified PageRank with damping 0.5 but the code used the web default 0.85. Citation chains are short and a citation is a weaker endorsement than a link, so a random surfer should restart sooner: Chen, Xie, Maslov & Redner (2007, [arXiv:physics/0608255](https://arxiv.org/abs/physics/0608255)) use d = 0.5 for this reason. Raw PageRank also favours old papers; CiteRank (Walker et al. 2007, [arXiv:physics/0612122](https://arxiv.org/abs/physics/0612122)) restarts the walk at recent papers instead. For similar papers, Boyack & Klavans (2010) found bibliographic coupling at least as accurate as co-citation, both far better than direct citation, and a hybrid of citation and text signals best.
- **Decision:**
  1. PageRank d = 0.5 and CiteRank (teleport ∝ exp(−age/τ)) over the in-corpus graph. Citations of papers more than a year newer than the citing paper are dropped as metadata errors. Both are exported as per-(year, field) percentiles, so a 2024 paper is compared with 2024 papers.
  2. Similar papers = a blend of IDF-weighted, cosine-normalised co-citation and bibliographic coupling (chunked sparse top-k) and exact embedding similarity. The weights are fitted by logistic regression on held-out citations, split by citing paper. Each paper keeps its top 20, with a 2-bit bucket per component, so the page can say why a paper is similar.
  3. The citation map reads a bounded ego graph: the paper's graph block, the card blocks of at most 150 nodes (≤ 50 per kind, kinds interleaved so no kind crowds out the others) and at most 12 more graph blocks for the edges between neighbours, flagged `edgesPartial` when some are missing. It is laid out in the browser along a time axis (x = year) and a relationship axis (citing above, references below, similar level), drawn on a canvas, with an equivalent list of links for keyboard and screen-reader users.
  4. Citation expansion for Deep Search: papers linked to at least two of up to 20 seed results, capped at 40, with `graph_hits` as a feature.
- **Alternatives:** d = 0.85 (the web value; ranks long citation chains of old papers higher); raw citation counts only (no field or age normalisation); WebGL graph libraries such as sigma.js (pay off from about 10k nodes; 150 do not need them); a free-form force layout without a time axis (looks busy and says less).
- **Consequences:** On the sample's 5,000 held-out citations the blend reaches MAP 0.086 against 0.058 (co-citation), 0.046 (coupling) and 0.073 (embeddings alone); nDCG@20 0.115. The citation map costs at most ~14 block reads beyond the cards and lays out in ≤ 15 ms of script per frame at 4× CPU.

## ADR-033: Adaptive rerank: browser-sent texts under an HMAC token; rerank degrades before dense retrieval
- **Status:** Accepted · 2026-12-23 (Phase 3.8, 3.9; doc 06 §6–7, §10)
- **Context:** The cross-encoder (`@cf/baai/bge-reranker-base`, the only Workers AI reranker, ~283 neurons per million tokens) needs the title and snippet of each of the top 25 results. Reading them on the Worker means about 2 MB of card blocks at 1M papers, and spike 08 measured ~4 ms of CPU per MB of asset bytes, so that cannot fit in 10 ms. The browser already has these texts on screen. The daily allowance is shared: 2,800 neurons buy about 3,000 reranks, and the 400-neuron `embed_query` bucket about 8.5k–13k uncached queries.
- **Decision:**
  1. `POST /v1/search/rank` decides with QPP rule v1 (lexical/dense overlap@10 and the top score gap) whether a rerank should help. If so, it issues a `rerank_token`: HMAC-SHA256 (WebCrypto, key `RERANK_KEY` from `wrangler secret`) over the query, the top-25 doc ids, their LTR scores, the index version, a nonce and a 120 s expiry. No key, no token.
  2. The browser renders the LTR order first, then sends `POST /v1/search/rerank` with the token and the 25 titles (≤ 300 chars) and snippets (≤ 320 chars) it shows. The Worker verifies the signature and expiry and that the items are exactly the token's ids, in order. Then, in one BudgetDO call, it checks the per-IP rate (30/min), claims the nonce (single use) and reserves neurons. It calls the model with a 600 ms timeout and returns `final = α·z(ce) + (1−α)·z(ltr)` (α = 0.5 until tuned on CitCtx-dev; flat score lists never reorder). Any failure keeps the LTR order (`degraded: ["rerank"]`).
  3. The page reorders rows in place with a short FLIP animation (none under reduced motion), keeps keyboard focus on the same paper, and announces "order refined" politely.
  4. Degradation order is a BudgetDO rule, not luck: a spent `embed_query` borrows from today's unspent `rerank`, so reranking runs out first and dense retrieval last. After 18:00 UTC `rerank` may borrow unused `reserve`. `embed_delta` neither lends nor borrows. The rank step issues tokens only while at least 1 neuron (one rerank) is left.
- **Trust model:** texts come from the client, so a client can make the cross-encoder score different texts for the signed ids. That only changes its own result order, as with the candidate lists of ADR-031. The token, the size caps, the nonce, the rate limit and the bucket bound what it can spend.
- **Alternatives:** read the cards on the Worker (over the CPU limit at 1M); rerank every query (budget gone by late morning with no benefit on easy queries); no token, only a rate limit (anyone could spend the bucket with arbitrary texts and ids); independent buckets (the order in which features fail would depend on traffic).
- **Consequences:** A synthetic busy day (40k searches, Zipf queries, 1.5k new papers, 20 Deep runs) ends with every bucket under its cap. Rerank is refused from 10:58 UTC and query embeddings only from 22:04 UTC. All new papers are embedded, and only 7 tokens are refused for budget against 3,559 reranks (`apps/worker/test/budget-sim.test.ts`). The rerank costs one more Worker request per reranked search.

## ADR-034: The learned ranker trains on citation contexts with popularity balancing, and ships only if it beats fusion on judged queries
- **Status:** Accepted · 2026-12-24, ship criterion met by ADR-035 (Phase 3.6, 3.7; doc 06 §5, doc 08 §2)
- **Context:** The first LambdaMART model, trained on CitCtx-RPDE (unarXive citing sentences whose cited paper is in the corpus), beat RRF on CitCtx-test (nDCG@10 0.393 vs 0.225) and lost badly on held-out LitSearch (0.199 vs 0.442, row E0). Diagnosis, without tuning anything on LitSearch:
  1. *Popularity.* CitCtx labels come from citations, so 96% of training queries point at papers in the most cited fifth of the corpus. The citation-graph features carried 62% of the model's gain.
  2. *Not a corpus-source artefact.* On CitCtx-test the ranker gains as much where the cited paper is from the LitSearch side of the sample (0.207 → 0.416) as from the OpenAlex side.
  3. *Not train/serve skew.* LitSearch queries put through the training feature path (`ltr.ts dump`) and scored in Python give exactly the served numbers (RRF 0.442; the three models 0.199, 0.257, 0.247).
  4. *Transfer.* LitSearch targets sit mostly in the middle popularity buckets (30, 25, 114, 291, 137 queries from least to most cited), where CitCtx has almost no training data, and its questions differ from citing sentences. Even with the citation features hidden, the ranker loses (0.247).
- **Decision:**
  1. Training weights each query so that every popularity stratum carries equal weight (inverse propensity; strata are corpus-citation quintiles merged upward until each has ≥ 30 dev queries). Candidates are selected on the popularity-stratified dev nDCG@10 (Steck 2011). The first version had no minimum stratum size and picked a model on strata of 1–2 queries; the minimum was added after that run, and both are recorded in the training report.
  2. The ranker ships only if it beats C0 on held-out queries of the judged pool (UMBRELA grades from two local LLM judges, whose agreement with human experts is measured on the public CSFCube and TREC-COVID judgements; doc 15), after which LitSearch is run once as confirmation. Until then the manifest carries no `ltr` and serving uses the C0 order (`degraded: ["ltr"]` does not apply: no model is the configured state).
  3. LitSearch reports every variant as its own row: E (balanced, the dev choice), E0 (unweighted), E2 (balanced, citation features hidden).
- **Evidence (sample, LitSearch nDCG@10):** C0 0.442; E 0.257; E0 0.199; E2 0.247. Balancing is a real improvement over E0 (+0.057, p = 0.003 after Holm), but no CitCtx-trained ranker approaches C0.
- **Alternatives:** ship E anyway (it is worse than the order it replaces); drop LTR from the project (loses RQ2, and judged labels may fix it); tune on LitSearch (would leave no held-out test).
- **Consequences:** The search quality served today is C0's. LTR becomes an experiment with a stated ship criterion, and the report can show why citation-context supervision alone misleads a ranker.

## ADR-035: The learned ranker trains on judged generated queries and ships (Qwen3 labels, no citation-graph features)
- **Status:** Accepted · 2026-12-25 (Phase 3.7; doc 15; follows ADR-034)
- **Context:** ADR-034 held the ranker back until one trained on judged labels beat C0 on held-out judged queries. Doc 15's plan produced that data: 972 generated queries (popularity-stratified source papers, never LitSearch or CitCtx-dev/test targets), 964 kept by the consistency filter (the source paper is among the fused candidates), pooled to 36,414 query–paper pairs.
- **Judge choice (changed after seeing results, disclosed):** the expert calibration (984 pairs from CSFCube and TREC-COVID, `out/<profile>/calibration/report.json`) gave mean quadratic κ 0.497 for Qwen3-8B alone, 0.272 for Llama-3.1-8B, and 0.500 for the minimum of the two, which the pre-set rule (best mean κ) selected. On CSFCube, Qwen3 (0.525) agrees with the experts more than two experts agree with each other (0.468); Llama over-grades in 53–57% of pairs. The pool was judged by **Qwen3 alone**: the 0.003 gap is far inside sampling noise, and one judge halves the GPU time (about 6 h instead of 12). `ltr/judged-labels.json` records the rule used next to the calibration's choice.
- **Decision:** ship the candidate the judged-dev selection picked, **LambdaMART on judged labels with the citation-graph features hidden** (61 trees, `ltr-10645f075df1`; parity max |Δ| 0 over 12,752 rows). Of the three candidates (judged; judged + CitCtx as a 0.34%-weight auxiliary; judged without the citation graph), it had the best popularity-stratified dev nDCG@10 (0.812).
- **Evidence:**
  - *Ship gate (judged-test, 112 queries, nDCG@10):* RRF 0.799 → ranker 0.815, p = 0.038 (paired randomisation); the least-cited strata improve too (0.768 → 0.788). Passed.
  - *LitSearch, run once afterwards (597 queries):* nDCG@10 0.442 → 0.464 (+0.022, p = 0.005, Holm-adjusted 0.087); R@20 0.632 → 0.663 (+0.032, p = 0.007, Holm 0.115). The direction confirms the gate; after correction over the whole ablation table it is not significant at 0.05. Rows E0 and E2 now name the superseded CitCtx rankers (runs from 2026-12-24); E is the shipped model.
  - *Behaviour tests (thresholds fixed before any run):* exact title at rank 1, 93.0% with RRF → **98.5%** with the ranker (needs 95%); surname + two topic words in the top 10, 79.0% → **88.0%** (needs 80%). The test now scores the served order (the ranker when the index ships one); it had been scoring RRF only.
- **Alternatives:** keep RRF (fails both behaviour checks and loses on both judged-test and LitSearch); use the two-judge "min" rule (same label quality on calibration, twice the GPU time); add the CitCtx auxiliary (lower dev score).
- **Consequences:** the index ships `ltr`; the Worker's `/v1/search/rank` reorders the fused top 150. Citation influence still reaches users through the paper pages and the graph view, not through ranking. The 1M index retrains nothing: the same model ships, with the behaviour tests and LitSearch re-run on the full index before deploy.

## ADR-036: The index builder streams, with postings blocked by term hash
- **Status:** Accepted · 2026-12-25 (Phase 3.5; doc 05 §7)
- **Context:** The first builder held the corpus, every posting and the finished index in memory: 1.1 GB for the 98,821-paper sample, so about 11 GB at 1M, too close to the 16 GB of a GitHub Actions runner (doc 05 §8.2). It would also have failed outright: it interned every distinct term, rare bigrams included, in one JavaScript `Map`, which holds at most 2^24 entries.
- **Decision:**
  1. `IndexBuilder` takes documents one at a time in doc-id order (one Parquet row group in memory, 8,192 rows) and writes each file as soon as it is complete.
  2. The lexical index uses blocked sort-based indexing (Manning, Raghavan & Schütze, *IR*, ch. 4), with blocks cut by the high bits of the term hash instead of by document. Each (document, term) pair is a 16-byte entry in one of 64 spill files; a term's postings are all in one partition, so there is no merge phase and no global vocabulary. The global impact quantile that scales impacts to u8 is found exactly with two histogram passes over the float bit patterns.
  3. There is one code path: tests and fixtures run the same builder with an in-memory sink and spill. The original in-memory writer is kept only as a test oracle.
  4. Files are built in a staging directory and renamed into place after every gate passes, so a failed build never damages an existing index. Per-file gates (size, checksum through the production reader, duplicates) run as files are written; two gates read files back: up to 10,000 evenly spaced documents must decode to their source rows, and the title terms of about 200 of them must lead back to the paper with the title bit set. "Expected paper ranks first" is measured by the behaviour tests (doc 08), which use the full ranking.
- **Evidence:** On the sample the output is byte-identical to the old builder's (`sha256_tree` `bc2e5967…`), and to itself for 1, 4 and 64 partitions on the fixture. Peak memory with small row groups and a 512 MB heap limit: 0.31 GB at 30,000 papers, 0.51 GB at 98,821, in the same build time (66 s). A straight line through those two points gives about 3 GB at 1M; that is an extrapolation until the full build has run (`build-report.json` records `peakRssBytes`).
- **Alternatives:** blocks by document with a k-way merge (the textbook form; needs a merge and a term dictionary per block); a larger heap (leaves the `Map` limit and the runner limit); SQLite or DuckDB for the sort (a second engine for one step, and impacts would still be computed in TypeScript).
- **Consequences:** The build needs temporary disk space, 16 bytes per (document, term) pair. Two terms with the same 64-bit hash cannot be told apart by their text; a collision is detected, and stops the build, when both occur in one document or when one is a bigram and the other is not. The chance of any collision among 30M terms is about 2 in 100,000.

## ADR-037: Vector clustering reads a memory map in blocks
- **Status:** Accepted · 2026-12-25 (Phase 3.3; doc 04 §8)
- **Context:** `build_ivf` and its ANN gate each made full float32 copies of the vectors: 4.3 GB per copy at 1,044,636 × 1024, with up to three alive at once. That does not fit the 15.6 GB build PC next to the rest of the pipeline.
- **Decision:**
  1. The vectors stay a memory-mapped float16 file. Rows become float32 in blocks of 32,768, or one cluster at a time for the centroid means.
  2. K-means trains on at most 256 rows per centroid. faiss already did this by default; the pipeline now draws the same sample itself (faiss's seeded permutation), so the full matrix is never loaded. Every row is then assigned in blocks.
  3. The ANN gate finds the exact neighbours of its 1,000 query papers in one blocked pass, keeping only the best 100 per query.
- **Evidence:** On the 98,821-paper sample, the order-dependent codes, centroids, scales and cluster boundaries are byte-identical to the previous export, and the gate gives the same numbers (10@100 0.9313, 100@100 0.7295). Build 3.6 s, gate 8.9 s. The largest array at 1M is the training sample, about 2.2 GB; the 1M run has not been measured yet.
- **Alternatives:** fewer training rows per centroid (less memory, but a different index); k-means on the GPU (faiss has no GPU package for Windows); mini-batch k-means (another algorithm to validate for no gain at this size).
- **Consequences:** The index does not change, so earlier evaluation results stay valid. `ROW_CHUNK` trades memory for speed only.

## ADR-038: Graph features, similar papers and the export are columnar and blocked
- **Status:** Accepted · 2026-12-25 (Phase 3.4; doc 05 §6)
- **Context:** `rpde index` turned the corpus into one Python object per paper and one dictionary per exported row, and built every candidate pair of similar papers in memory (up to 90 per paper). The full corpus has 1,044,636 papers and 19.3M in-corpus citations; the most cited paper has 66,611 citers in the corpus, and the shared-reference comparison costs 2.6 × 10^10 multiplications.
- **Decision:**
  1. Each step reads only its own corpus columns, as Arrow arrays. Feature columns are released before clustering; texts are read only for the export, which writes one row group (8,192 papers) at a time.
  2. Similar papers are built for 32,768 papers at a time, keeping only the 20 selected per paper. The u8 scores are scaled over all selected pairs at the end, so block size does not affect the result.
  3. Sparse products are cut by estimated work, not by row count, so papers that cite a classic do not make one product very large.
  4. The blend is fitted from the candidates of the held-out citing papers only (10,000), not of the whole corpus.
- **Evidence:** On the 98,821-paper sample, `docs.parquet`, `graph.parquet`, all eight arrays, the benchmark queries and `meta.json` are identical to the previous export (80 s, peak working set 3.1 GB, a large part of it CUDA and BLAS libraries). The 1M run has not been measured yet.
- **Alternatives:** DuckDB or Polars for the joins (another engine for what a few NumPy calls do); ignoring very highly cited papers in the shared-reference signal (cheaper, but changes the result; IDF weighting already makes them count little).
- **Consequences:** Exact embedding neighbours still compare all papers with all papers. That takes minutes on the GPU but far too long on a CPU-only GitHub runner, so the weekly merge (Phase 4) must update similar papers incrementally.

## ADR-039: The rerank blend weight is chosen on judged queries, and rerank ships only if it helps
- **Status:** Accepted · 2026-12-25 (Phase 3.8; doc 06 §6-7; amends ADR-033's α and skip rule). The decision rule below was written before any result was seen.
- **Context:** The adaptive rerank (ADR-033) is built but was never measured: α = 0.5 is a placeholder. ADR-034 has since shown that settings tuned on CitCtx mislead the ranker, so α should not be tuned there as first planned. Workers AI documents a newer `@cf/baai/bge-reranker-base-v2`, but on 2026-12-25 the API answered "No such model" and the account's model list did not contain it, so `bge-reranker-base` is the only candidate. The literature does not settle whether blending helps: Askari et al. (arXiv 2301.09728) report that a linear combination with BM25 can lower a cross-encoder's effectiveness, and Jacob et al. (arXiv 2411.11767) that reranking deeper eventually hurts.
- **Decision rule (fixed in advance):**
  1. *Input:* what production sends: the first page (20 papers) in the learned ranker's order, title + card snippet.
  2. *Choice:* α in {0, 0.1, … 1} with the best popularity-stratified nDCG@10 on judged-dev; ties go to the smaller α. α = 0 means "do not rerank".
  3. *Ship gate:* on judged-test, reranking every query must beat the ranker's order (paired randomisation, p < 0.05) and must not be worse on the two least-cited strata. The same gate as ADR-035.
  4. *Adaptive rule:* QPP rule v1 is reported on judged-test as share of queries reranked and share of the gain kept.
  5. LitSearch rows G (title + 1,200 characters), G1 (card snippet) and H (adaptive) are run once afterwards and reported whatever they say.
- **Known bias:** the labels come from Qwen3-8B, and the ranker was trained on the same judge, which may favour the ranker over a cross-encoder it has never seen. LitSearch, with human-made labels, is the check on that.
- **Result:** α = 0.4 was best on judged-dev (stratified nDCG@10 0.812 → 0.820). On judged-test the gate passed: 0.815 → 0.828, p = 0.005, and 0.788 → 0.810 on the two least-cited strata. On LitSearch, run once, the same setting gives 0.464 → 0.471, which is not significant (p = 0.30). So the rerank ships with a gain shown on the judged queries only.
- **Rechecked on the 1M index with the ranker of ADR-047 (2026-12-26):** the same rule now chooses α = 0.3 (judged-dev 0.793 → 0.803). On judged-test the gate passed: 0.800 → 0.817, p = 0.0001, and 0.773 → 0.794 on the two least-cited strata. These searches had been used before, so this is a recheck, not a new confirmation. Production uses 0.3.
- **The skip rule is dropped.** Rule v1 reranked 100% of the judged-test and LitSearch queries, so row H equals row G1. On judged-dev neither engine overlap, score gap, query class nor length correlated significantly with the gain (strongest: overlap, ρ = −0.14, p = 0.12). Production now reranks every first page while the day's bucket lasts, about 3,000 a day at ~0.9 neurons each. Rule v1 stays in `tools/eval-runner` so row H can be reproduced.
- **Longer text is better on LitSearch, and is left open.** Row G (1,200 characters) scores 0.504 against row E's 0.464 (Holm p = 0.003). *Disclosure:* that result prompted a follow-up on the judged queries at 300, 600 and 1,200 characters: dev 0.820, 0.823, 0.829; test 0.828, 0.832, 0.832 (300 vs 1,200: p = 0.30). A later switch to longer text would therefore be partly guided by LitSearch, and its LitSearch score could no longer be called held out.
- **Why not now:** the browser only has the 300-character snippet. Full doc blocks would add 2 to 3.6 MB per search, and the static route ignores byte ranges (it answers 200 with the whole file). The workable form is a separate store with the rest of the text, fetched after the first results show: about 0.8 MB more per new search on the sample and about 2,040 more files at 1M papers, with ~3x the neurons per call. How many blocks a page touches at 1M papers is unknown until that index exists, so the choice is made then. The store is additive: no existing file changes.

## ADR-040: Daily new papers come from arXiv's query API, one small step per cron run
- **Status:** Accepted · 2026-12-26 (Phase 4; doc 05 §8.1, doc 06 §3.3; amends ADR-001 and ADR-022). Measured locally; CPU on Cloudflare still has to be measured at the next deploy.
- **Context:** Three parts of the planned daily job do not work at $0 or in 10 ms of CPU.
  1. *OpenAlex updates are a paid feature.* With the free key, `from_created_date`, `from_updated_date` and sorting by `created_date` answer 403 "Plan upgrade required", and the changefiles endpoint was retired in August 2026. `from_publication_date` stays free.
  2. *arXiv OAI-PMH pages are too large.* One day of `set=cs` came as one page of 1,300 records and 4.1 MB, and the client cannot choose the size. Receiving costs about 4 ms of CPU per MB (spike 08), before any parsing.
  3. *D1 BLOBs reach a Worker as arrays of numbers,* so reading 700 KB of packed codes would cost more CPU than the whole search.
- **Decision:**
  1. **Source:** the arXiv query API (`cat:cs.* OR cat:stat.ML`, 25 papers per page, about 60 KB), free and without a key. Papers from other publishers join in the weekly merge through OpenAlex's `from_publication_date`.
  2. **One step per run:** a cron every 2 minutes either reads one page or embeds one batch of 8, alternating, and an idle run costs a few D1 rows. The papers, their FTS rows, the counters and the sweep's position are one D1 transaction, so a run that dies changes nothing and is repeated.
  3. **Sweeps:** once a day after 02:00 UTC, over the last 7 days of submission dates, because arXiv announces papers days after submission. Newest first: papers announced during a sweep push others to later pages, so a page may repeat papers but not skip any. A new deployment starts 28 days before its index was built.
  4. **Skipping known papers:** the index carries `idmap/recent-arxiv.bin`, the arXiv ids of the build month and the three before it (tens of KB). Resolving 25 ids through the hashed ID map would read up to 25 files of over 100 KB each.
  5. **Vectors as base64 text:** the full float16 vector in `delta_papers.vec` (the weekly merge needs it, since GitHub's machines have no GPU) and sign codes in `delta_vec_pack`, 1,024 papers per row. A record is 132 bytes, which base64 encodes without padding, so new records are appended by string concatenation in the transaction that stores the vectors. The int8 rescoring codes are dropped.
  6. **Search:** `/v1/search/embed` scans the packs with the base index's own scorer and returns the 20 nearest new papers; the browser passes them to `/v1/search/rank`, which merges them into the vector list **by score**. A new paper enters only by beating a base candidate. As a separate RRF list its best paper would have ranked beside the best base paper however weak the match.
  7. **A keyword match alone needs every word.** The delta's FTS query matches any word, and with 100 real papers in the trial "bert pretraining" put four unrelated new papers on the first page. A new paper now enters the keyword list only if it contains every word (filler words aside) or the vector side also ranks it. Requiring every word outright was tried and lost papers the vector side had confirmed.
- **Consequences:** about 5,500 matching papers are submitted a week, so a daily sweep is about 220 runs of the 720 a day. Embedding measured 0.35 neurons per paper (0.23 was assumed), so the 900-neuron bucket covers about 2,500 papers a day against about 800 new ones, and the first 28 days (about 22,000 papers) take about 9 days to embed; they are searchable by keyword before that. A revised abstract is not picked up until the weekly merge. The packs hold about 12,000 papers at most in one search (the newest); a weekly merge keeps the delta under that.
- **Read cost:** the trial's searches read 88 to 333 D1 rows each with only 100 new papers, above ADR-022's average target of 60. ADR-022's match guard (150 estimated matches) still bounds it: at 500 rows a search the 5M daily limit allows about 10,000 searches, more than the query-embedding budget does. To be re-measured with a full week of papers.
- **Open:** arXiv answered 429 to requests 14 seconds apart in the local trial. The job retries every run and spaces its requests by at least 2 minutes, but Cloudflare's outgoing addresses are shared, so the refusal rate has to be watched after the deploy.
- **Rejected:** *GitHub Actions for the daily job* (no CPU limit and it could reuse the Python code, but scheduled workflows stop after 60 days without repository activity, and the budget lives in the Worker). *Resuming an OAI page part-way:* the response still has to be received up to that point.

## ADR-041: The weekly merge updates similar papers instead of rebuilding them
- **Status:** Accepted · 2026-12-26 (Phase 4, first part of the weekly merge; doc 05 §8.2; follows ADR-038). Code: `similar_update.py`. The merge that calls it is not built yet.
- **Context:** A full build compares every paper with every other one. That needs a GPU at 1M papers, and GitHub's free runners have none. About 5,500 new papers arrive a week.
- **Decision:**
  1. A full build saves its state in `similar.npz`: the pairs, their unrounded scores, the blend weights and the byte scale.
  2. An update makes one exact pass of the new papers over all vectors. New papers get their lists from the same candidates and blend as a full build.
  3. In the same pass, an existing paper takes a new one into its list when text similarity alone beats its current last entry, or when the pair is among the new paper's own candidates (which carry the citation signals).
  4. New scores use the saved scale, so stored bytes stay comparable between weeks.
- **Evidence:** On the 98,821-paper sample with the newest 2,000 papers held out, all new papers' links equal a full rebuild's. For existing papers the update holds 98.7% of the rebuild's links (98.0% without any update) and finds 93.6% of the new papers the rebuild puts there. The update took 5 s; each full comparison took 96 s. At full size, the citation step (real citations) took 5 s and the pass for 5,500 papers (sample vectors repeated to 1,044,636 rows) 90 s on 8 CPU threads, at a peak of 5.3 GB committed memory. That run did not include merging the ~21M saved pairs.
- **Limits:** Links between two existing papers do not change, even when a new paper cites both, and the weights and scale stay as fitted. A full rebuild on the GPU corrects this. The merge must append new papers and keep existing rows in place, or the saved state no longer matches.
- **Rejected:** *searching the clustered index instead of all vectors* (faster, but approximate, and 90 s is affordable); *updating new papers only* (existing papers would never show newer work).

## ADR-042: The weekly merge appends to the corpus and keeps its state in private GitHub releases
- **Status:** Accepted · 2026-12-26 (Phase 4; doc 05 §8.2; amends ADR-040's plan for other publishers and the planned Hugging Face store). Rehearsed on the sample with a local D1; it has not run on GitHub or on 1M papers yet.
- **Context:** New papers collect in D1 and must move into the static index every week, without the user's PC, without a GPU and without a moment in which a paper is in neither place.
- **Decision:**
  1. *Append only.* Existing papers keep their row; a new record of a known paper only fills gaps, and may not bring in an id that another paper has. Vectors and similar-paper lists therefore stay valid. A gate compares every old title and abstract with the previous corpus.
  2. *Merge a prefix, purge that prefix.* Papers are embedded oldest first, so the rows before the first one without a vector are complete. The purge names the last merged id and is one set of statements that starts by logging the index version, so a second run fails before it removes anything.
  3. *Order:* deploy, smoke test, store the output, purge. Each step needs the one before.
  4. *Quality gate:* production order on LitSearch from stored query vectors, at most 0.02 below the last full build, not the last week, so small losses cannot add up. Nothing is chosen by these scores, so LitSearch stays a test set; they can only stop a deploy.
  5. *Journals and conferences* are read weekly from OpenAlex and queued in D1 beside the arXiv papers. The Worker embeds them within its budget. Only OpenAlex's core sources count: in the first half of December 2026 there were 54,676 recent computer-science works, mostly software and data deposits, and 5,761 with the filter. At most 5,000 a week are queued.
  6. *State in releases of a private GitHub repository* (`index-vN`, the last three, files under 2 GiB), so no Hugging Face account is needed (amends ADR-018). The code repository is public, which is what makes GitHub's 16 GB runners free; the output contains publishers' abstracts and must not be. The workflow stops if the data repository is not private.
- **Evidence (rehearsal):** 590 of 600 papers held out of the sample were merged (10 had no vector and stayed). The index step took 21 s and the build 77 s at 0.55 GB. R@20 was 0.663 before and after, nDCG@10 0.464 before and after. The purge left the 10 papers, and a second purge was refused. The intake found 11,851 papers from the last 35 days that the filter accepts and queued the newest 5,000.
- **Limits:** queued journal papers are embedded before arXiv papers that arrive later, so on a large week a new arXiv paper can wait two to three days for its vector (keyword search finds it at once). Citation counts of existing papers are not refreshed. After a rollback that follows a purge, the merged week is missing until the next deploy.
- **Open:** memory and time on GitHub's 16 GB runner at 1M papers; whether D1 applies a multi-statement command as one transaction remotely; how long the 19,000-file limit lasts at up to 8,000 papers a week, to be computed from the first full build.
- **Rejected:** *embedding on the runner* (hours of CPU a week, when Workers AI has free budget left); *rebuilding the whole corpus weekly* (needs the GPU for similar papers).

## ADR-043: Deep Search runs in the browser; Clef-Flash grades, GLM-4.7-Flash writes
- **Status:** Proposed · 2026-12-26 (Phase 5; supersedes ADR-015). Built, and switched off until it passes the gate in its design, [16](16-deep-search.md).
- **Context:** ADR-015 put each run in a Durable Object that retrieved on the server. Since then, retrieval was measured at 15–20 ms of CPU against a limit of 10 ms, and moved to the browser (ADR-031). The model it planned was retired on 2026-11-20.
- **Decision:** (1) The browser runs every search of a run and follows the citations. (2) The Worker offers three small endpoints that only call models, tied together by a signed run token with a call limit per run. (3) `clef-flash` grades papers ten at a time; `glm-4.7-flash` writes sub-searches and reasons. (4) The original question is always searched too. (5) The writer has a named alternative, because Workers AI retires models; without the grader the fused list stands.
- **Evidence:** on 450 expert-graded pairs, Clef-Flash orders papers better than the site's reranker (AUC 0.847 against 0.704) and the local Qwen3-8B judge (0.770), at 1.5 neurons per paper and 0.4 s for ten ([spike 09](spikes/spike-09-deep-search-models.md)). Citation expansion lifts R@100 from 0.806 to 0.836 (row F).
- **Consequences:** + no Durable Object class, WebSockets or login needed; 26–47 runs a day. − A run ends when its tab closes. − Whether several searches beat one on our engine is not known yet.
- **Rejected:** *grading with GLM* (better agreement on exact grades, but twice the price, slower, and it orders papers less well); *a Durable Object that only coordinates* (state on the server for a run of under a minute).

## ADR-044: Exact titles first; surnames recognised in plain queries
- **Status:** Accepted · 2026-12-26
- **Context:** Two things searchers expect did not always work. A survey named after a paper could outrank the paper itself ("Deep Residual Learning for Image Recognition"). A surname typed without `author:` was matched only against titles and abstracts, so "Vaswani attention" missed the paper.
- **Decision:** (1) The web app moves a result whose whole title equals the query to the top of the first page, before and after reranking. (2) Short keyword queries also try each word as a surname, using the author terms already in the index. A word counts as a surname only when more papers have it as an author than in their text.
- **Evidence** (sample index, learned ranker, before the cross-encoder):

| Check | Before | After |
|---|---|---|
| Author cases, tuning set (400): paper in top 10 | 89.8% | **98.5%** (35 better, 0 worse) |
| Judged dev queries (129), nDCG@10 | 0.811 | 0.813 (p = 0.53) |
| Author cases, held out (200) | 88.0% | **98.0%** |
| Exact titles, held out (200): paper first | 98.5% | **100%** |
| Judged test queries (112), nDCG@10 | 0.815 | 0.816 (p = 0.20) |

  The judged scores skip papers nobody graded, because the pool was built without surname matching. Counting those as irrelevant, dev is 0.811 → 0.809 (p = 0.31). The author cases are generated ("surname + two topic words"), so they show the feature works, not how often people search this way. The cross-encoder never sees author names; on 120 tuning cases it did not undo the gain (top 10: 97.5% → 99.2%).
- **Consequences:** + no index change and no extra read for titles. − Surname guesses cost about 2.6 reads and 150 KiB on a three-word query; the limit of 22 reads holds. − The server fallback gets neither: it has no CPU to spare. − A title below the first page is not promoted. The ranker was not retrained.
- **Rejected:** *title keys in the ID map* (finds a title wherever it ranks, but adds a read to every search and about 40% to those files, for no case we measured); *always adding surname terms* (common words that are also names, such as "long", would pull in unrelated papers).

## ADR-045: Limits per visitor in two layers; strict security headers
- **Status:** Accepted · 2026-12-26
- **Context:** Only reranking and Deep Search had a limit per visitor. One script could use up the day's AI allowance (10,000 neurons), after which every visitor gets keyword results without refinement. The site also sent no security headers.
- **Decision:** (1) *Floods:* every `/v1/*` request passes Cloudflare's rate-limit binding, 300 units a minute per visitor. It needs no Durable Object call. It fails open, because the daily budgets still hold. (2) *Fair share:* BudgetDO, which is exact, caps each visitor at 2,000 new query embeddings and 1,000 reranks a day, about a third of the rerank budget. Past that, searches still work with less refinement. (3) A visitor is an IPv4 address or an IPv6 /64. (4) Endpoints that spend neurons refuse browser requests from other sites. (5) A CSP that starts from `default-src 'none'` and allows the one inline script by a hash computed at build time, plus the other headers in [13](13-engineering-standards.md) §8.
- **Consequences:** + one visitor cannot spend the day's allowance; injected scripts do not run; the site cannot be framed. − A classroom can share one address, so the limits are generous: about 75 searches a minute. − The binding counts per Cloudflare location and approximately. − Many addresses together can still use up the AI budget; the site then falls back to keyword search. − **A refused request still counts towards the free 100,000 Worker requests a day.** A determined flood can use those up, and searches then fail until midnight UTC; pages and paper data keep loading, since static files are not counted. Stopping that needs a firewall rule in front of the Worker, which needs our own domain. − Cloudflare's pages do not say whether the binding is on the free plan; the first deploy will show it. If it is refused, the daily shares still protect the AI budget.
- **Rejected:** *only BudgetDO* (a round trip and a write for every request); *firewall rate-limiting rules* (not available on `workers.dev`); *a CAPTCHA on every search* (friction for every visitor; kept as an option if abuse happens); *`unsafe-inline`* (gives up most of what a CSP is for).
- **Sources:** [rate-limit binding](https://developers.cloudflare.com/workers/runtime-apis/bindings/rate-limit/), [Workers limits](https://developers.cloudflare.com/workers/platform/limits/), [static asset headers](https://developers.cloudflare.com/workers/static-assets/headers/), [OWASP headers](https://cheatsheetseries.owasp.org/cheatsheets/HTTP_Headers_Cheat_Sheet.html), [OWASP API4:2023](https://owasp.org/API-Security/editions/2023/en/0xa4-unrestricted-resource-consumption/), [strict CSP](https://web.dev/articles/strict-csp).

## ADR-046: Papers over 1,024 tokens are embedded at full length
- **Status:** Accepted · 2026-12-26
- **Context:** The parity check on the finished 1M vectors failed: mean cosine 0.9998, but one paper at 0.943 against a minimum of 0.97. It was the only paper of the 1,000 over 1,024 tokens. The GPU run cut it there; Workers AI reads on. The check on the sample had not drawn such a paper.
- **Decision:** After the bulk run, papers over 1,024 tokens are embedded again one by one with a limit of 8,192, longer than any text in the corpus. That is 882 of 1,044,636 papers. The matrix tag records the new limit, so older matrices are upgraded before an index can be built. The gate stays as it was, and now also draws 48 long papers.
- **Evidence** (local GPU against Workers AI):

| Papers | Before | After |
|---|---|---|
| 1,000 random: mean / min cosine | 0.99984 / 0.9425 | 0.99989 / **0.99973** |
| 48 long (over 6,000 characters): mean / min | not checked | 0.99989 / **0.99981** |

- **Consequences:** + base papers and daily papers follow the same rule. − The sample's published scores were measured before its own long papers were updated.
- **Rejected:** *lowering the gate* (the mismatch was real); *cutting text in the Worker* (it would need the tokenizer there, and loses text); *8,192 for the bulk run* (one long paper in a batch of 16 overflows 8 GB).

## ADR-047: A citation boost after the ranker
- **Status:** Accepted in part · 2026-12-26. The boost failed its gate twice and is off; the ranker retrained on the 1M index passed and ships.
- **Context:** On 1M papers, well-known papers are found and then placed too low (GraphSAGE 105th, FedAvg 70th). The ranker learned from topic grades, and such grades cannot show which of many on-topic papers people look for.
- **Decision under test:** `score = z(ranker) + β · level/15`, where `level` is the paper's log-scaled citation count in 16 steps, stored in one small file ([04](04-storage-and-index-format.md) §6.1). The boost is bounded and can only raise a paper. It is applied before the reranker, by one function shared by the Worker and the evaluation. A word now counts as a surname with at least a quarter as many author papers as text papers (before: more).
- **How it is measured:** *known-paper searches*, written by Qwen from 1,350 papers (1,012 usable), where the right answer is the source paper; and the graded searches, graded again on the 1M index. 600 sources were drawn in proportion to their citations. Their average is the citation-weighted success, which **assumes people look for papers about as often as they are cited**. Two thirds tune, one third confirms. The plan said 900 sources; it was raised to 1,350 before any result.
- **First result (failed):** tuning chose total citations, β = 1. On the confirming searches:

| Check | Before | After | Needed | |
|---|---|---|---|---|
| Known papers found in the top 10, citation-weighted (153) | 81.7% | 83.7% | better, p < 0.05 | **fails**, p = 0.25 |
| Graded nDCG@10 (112) | 0.784 | 0.786 | at most 0.01 lower | passes |
| Little-cited known papers (68) | 82.4% | 80.9% | at most 2 points lower | passes |
| Little-cited graded nDCG@10 (43) | 0.755 | 0.750 | at most 0.01 lower | passes |

- **Second result (failed):** as planned before the first test, the 683 usable training searches were graded on the 1M index and four rankers were retrained, with a citation feature that may only raise a score. Two of them also learned from the known-paper tuning searches, scored by cross-validation. The rule chose the ranker with half weight on those searches, plus β = 2. **This was the second use of the confirming searches**, so it is weaker evidence than a first use:

| Check | Before | After | Needed | |
|---|---|---|---|---|
| Known papers found in the top 10, citation-weighted (153) | 81.7% | 86.9% | better, p < 0.05 | passes, p = 0.02 |
| Graded nDCG@10 (112) | 0.783 | 0.790 | at most 0.01 lower | passes |
| Little-cited known papers (68) | 82.4% | 75.0% | at most 2 points lower | **fails** (5 fewer found) |
| Little-cited graded nDCG@10 (43) | 0.755 | 0.768 | at most 0.01 lower | passes |

- **What went wrong:** the choice rule looked at well-known papers and topic quality, but not at little-cited papers, although the gate does. On the tuning searches the chosen setting already lost 3.4 points there. The same ranker with no boost lost nothing on any of the three measures (well-known 76.5% → 80.4%, little-cited 79.3% → 80.0%, graded 0.787 → 0.793), but it has not been confirmed on searches it was not chosen on.
- **Not shipped.** Neither the boost nor a retrained ranker goes live without a pass on new searches: the confirming set has now been used twice.
- **Last test, fixed before its searches were written:** the ranker "graded + known 0.5" without a boost (β = 0), on known-paper searches from 1,000 new papers (600 drawn by citations, 200 from each of the two least-cited levels), with the same four checks, run once (`ltr/confirm.py`). The graded test searches are reused. If it fails, ranking work stops and the current ranker is kept.
- **Third result (passed):** 727 of the 1,000 papers gave a usable search.

| Check | Before | After | Needed | |
|---|---|---|---|---|
| Known papers found in the top 10, citation-weighted (438) | 74.0% | 78.1% | better, p < 0.05 | passes, p = 0.0001 |
| Little-cited known papers (289) | 84.1% | 86.2% | at most 2 points lower | passes |
| Graded nDCG@10 (112, third use) | 0.783 | 0.800 | at most 0.01 lower | passes |
| Little-cited graded nDCG@10 (43, third use) | 0.755 | 0.773 | at most 0.01 lower | passes |

- **Shipped:** the retrained ranker `ltr-475442c76468` and the looser surname rule, without the boost. The boost stays in the code as a build option that is off by default.
- **Sources:** [Craswell et al., SIGIR 2005](https://microsoft.com/en-us/research/?p=148032), [Elasticsearch rank_feature](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-rank-feature-query), [Semantic Scholar's ranker](https://github.com/allenai/s2search), [Vespa phased ranking](https://docs.vespa.ai/en/phased-ranking.html).

## ADR-048: The browser opens as many clusters as a search needs, up to 24
- **Status:** Accepted · 2026-12-26
- **Context:** On 1M papers the served vector search kept 81.6% of the exact top 10 for short searches. It opened about 9 of 2,295 clusters; on the sample 9 of 211 were enough. Its read limits were still those of the Worker (22 files, 0.75 MB of clusters), although retrieval has run in the browser since ADR-031.
- **Decision:** (1) After the nearest 8, a cluster is opened only while it is almost as near as the nearest one: `1 − s ≤ 1.4·(1 − s_best)`. (2) At most 24 clusters and 1.5 MB of cluster files. (3) The browser gets its own read limits, 38 files and 3 MB. The server fallback keeps its old limits, because it runs under 10 ms of CPU.
- **Evidence** (129 graded dev searches; the rule was to take the smallest setting that keeps 88% and passes the speed test):

| Setting | Exact top 10 kept | Clusters | Download, mean |
|---|---|---|---|
| Before | 81.6% | 9 | about 0.6 MB |
| Always 16 | 86.4% | 16 | 986 KB |
| **Up to 24, slack 0.4, 1.5 MB** | **88.8%** | 15.9 | 977 KB |

  Speed on the 1M index, real browser at 4G speed against the Worker on the dev PC: first search 1.27 s (limit 1.5 s), repeat 0.20 s (limit 0.4 s), longest script in a frame 34 ms (limit 50 ms). The live figures are recorded after the deploy.
- **Consequences:** + better recall for the same download as always opening 16. − About 0.4 MB more per new search than before.
- **Rejected:** *more clusters for everyone* (32 keep 91.2% but need 1.9 MB); *each vector in two clusters* (SOAR: about 1.1× at 1M vectors, and the vector files would double in size).
- **Sources:** [SPANN](https://arxiv.org/abs/2111.08566) (query-aware pruning of clusters), [SOAR](https://arxiv.org/html/2404.00774v1).

## ADR-049: The Worker loads every paper's features at once
- **Status:** Accepted · 2026-12-26. Loading on a request proved too expensive live; since ADR-052 the features are loaded at start-up, and the live gate passes (ADR-053).
- **Context:** Features were stored as 32 chunks of 12-byte records, and a new isolate loaded 2 chunks on its first request and 4 on each later one. Papers in a missing chunk skipped the filters. On the 98,821-paper sample there were only 4 chunks, so this hardly showed. On 1M papers one search's candidates lie in about 19 of 32 chunks: a new isolate would show papers from the wrong years, miss retracted ones and count facets wrongly for its first several searches. A site with few visitors runs mostly on new isolates.
- **Decision:** Store columns, not records. `feat/core.bin` holds the four columns that filters, facets and the ranker use, 4 bytes per paper (4.2 MB). `feat/impact.bin` holds the two columns that only two sort orders use. A file is loaded whole or not at all. The embed request, which precedes every rank request, starts the load.
- **Not shipped:** `pagerank_p`, `cite_pctl_age`, `venue_prior`, and for ranking also `velocity` and `citerank_p`. The current ranker does not use the citation ones, and rankers trained from now on see all five as missing. This also replaces the separate citation-level file of ADR-047.
- **Consequences:** + the first search on a new isolate is as correct as any other. + 6.3 MB instead of 12.5 MB, and 2 files instead of 33. − Receiving 4.2 MB costs an estimated 8–17 ms of CPU once per isolate (2–4 ms per MB, spikes 02 and 08), over the 10 ms limit for that one request. Requests of 13–20 ms on new isolates succeeded before, but this must be measured live; the deploy is rolled back if requests fail.
- **Rejected:** *more chunks on the first request* (the same bytes and more, without the guarantee); *asking the browser to send the features* (a client could then forge filters and ranking inputs).

## ADR-050: Searches read only the ids of new papers, and new papers have their own switch
- **Status:** Accepted · 2026-12-26 (amends ADR-040). Tested locally; the CPU on Cloudflare is not confirmed yet.
- **Context:** The first deploy of the 1M index (22:10 on 26 December) failed the CPU gate and was rolled back at 22:42 to the 98,821-paper version. p99 must be at most 9 ms for each endpoint:

| Live measurement | embed p50 / p99 | rank p50 / p99 | rerank p99 |
|---|---|---|---|
| 400 searches with ranking details | 3 / **12** ms | 7 / **24** ms | 4 ms |
| 200 searches as visitors send them | 2 / **15** ms | 6 / **17** ms | not run |

  No Worker request failed or was stopped by Cloudflare. In the second run 3 searches failed or fell back to the server: two reads of index files took over 8 s, and one request failed on the network. The daily job had started right after the deploy, so 99 to 124 new papers were in D1. Every local test had run without any.
- **Cause, rank:** each search fetched up to 50 new papers with their full abstracts (about 70 KB), parsed them and built cards, and showed a few at most.
- **Cause, embed (likely):** code that runs for the first time in an isolate. On the dev PC the first call of the query parser costs 5 ms, the score table for new papers 2.8 ms and decoding their codes 1.5 ms; later calls cost under 0.5 ms each. Decoding a week's 6,000 papers would take 4–8 ms at every load, so this part would have grown daily.
- **Decision:**
  1. Ranking reads only id, field and subfield of new papers. Title, authors and the first 301 characters of the abstract are read afterwards, for the new papers on the page shown. If that read fails, the page is answered without new papers (`degraded: delta`).
  2. `DELTA_SEARCH_ENABLED=1` includes new papers in searches. It is unset by default; collecting them does not depend on it.
  3. The 1M index is measured first without new papers, and then with them. Each has to pass the same gate, which is unchanged.
- **Open:** if embed still fails with new papers, their codes move to the browser, which scores the base index already (ADR-031).
- **Consequences:** + the size of an abstract no longer matters to ranking. + a problem with new papers can be switched off without giving up the 1M index. − one more small D1 read when the page shows new papers. − after the rollback the 2-minute schedule still fires, but the old version has no handler for it: each run logs an error and collects nothing.
- **Lesson:** a load test must include every data source that will be filled in production.

## ADR-051: The Worker warms its ranking code while it starts
- **Status:** Accepted · 2026-12-26; the warm-up's inputs were replaced by ADR-053. Live results are in ADR-052.
- **Context:** With new papers out of the searches (ADR-050), embed met the CPU gate in a live sample, but some rank requests still took 11–12 ms. Timed on the dev PC with the real model and 1M feature file, the first ranking of a fresh process costs 12–17 ms and every later one 1–2 ms. Three parts make up nearly all of the first one: scoring 200 papers with 79 trees (6.6 ms), parsing the query (4.2 ms) and checking the request body (3.4 ms). It is the price of running JavaScript that is not compiled yet. A site with few visitors runs mostly on new isolates.
- **Decision:** `search/warm-up.ts` runs the real functions 8 times on made-up data in global scope. [Cloudflare allows 1 second](https://developers.cloudflare.com/workers/platform/limits/#worker-startup-time) for that, separately from the 10 ms of a request. If it throws, the Worker starts anyway and logs it.
- **Evidence:** first ranking 12–17 ms → 1.2–1.5 ms on the dev PC, for about 30 ms of start-up.
- **Consequences:** + results are unchanged, because no ranking code changed. − a change to the ranking path must keep the warm-up's data valid; a test fails otherwise. − it relies on V8 keeping compiled code, which is an optimisation and not a guarantee, so the live gate still decides.
- **Rejected:** *ranking fewer candidates* (changes results, and would need a new quality test); *a hand-written body check instead of zod* (saves 3 of 16 ms and is easier to get wrong).

## ADR-052: The files every isolate needs are packed into the Worker
- **Status:** Accepted · 2026-12-26 (amends ADR-049: the features are still loaded whole, but no longer by a request).
- **Context:** On the live 1M index the first requests of a new isolate took 13–21 ms of CPU, because they received the 4.2 MB feature file and the ranker from the static assets. ADR-049 estimated this and accepted it for one request per isolate. In practice it reached two or three requests, and with few visitors new isolates are common enough to decide the p99.
- **Decision:** `assemble-site.mjs` also writes `.deploy-index/`: the manifest, `feat/core.bin` and `model/ltr.bin`, with a module that imports them. `deploy.mjs` puts that module in the place of `src/bundled-index.ts`, which is empty in tests and local development. The Worker opens the index in global scope, within the start-up limit of 1 second. Files that are not packed are read from the static assets as before, so both ways run the same code.
- **Consequences:** + a new isolate answers its first search from memory. + index and code cannot be mismatched, since one upload holds both. − the Worker grows from 0.4 to 4.6 MB (1.1 MB compressed; the limit is 64 MB) and every deploy uploads it. − deploying without `deploy.mjs` loses the packing, though search still works.
- **Live results of ADR-050 to 052** (26–27 December, CPU in ms, limit p99 ≤ 9; [data](results/index-1m-live-cpu.json)):

| Version | Searches | embed p50 / p99 / max (n) | rank p50 / p99 / max (n) | rerank p50 / p99 / max (n) | Failed |
|---|---|---|---|---|---|
| first deploy, ranking details on | 400 | 3 / 12 / 20 (339) | 7 / 24 / 39 (317) | 2 / 4 / 8 (251) | 0 |
| first deploy | 200 | 2 / 15 / 38 (142) | 6 / 17 / 61 (115) | not run | 3 |
| new papers off (ADR-050) | 400 | 1 / 5 / 6 (251) | 4 / 12 / 37 (225) | 1 / 4 / 4 (145) | 0 |
| + warm-up (ADR-051) | 400 | 1 / 5 / 21 (337) | 3 / 11 / 21 (169) | 1 / 3 / 5 (174) | 0 |
| + packed files (ADR-052) | 400 | 1 / 3 / 4 (303) | 3 / 6 / 17 (82) | 1 / 3 / 4 (139) | 0 |
| same version, more samples | 400 | 1 / 6 / 11 (387) | 4 / 11 / 15 (102) | not run | 0 |

  Cloudflare reports only some of the requests (n). The packed version passed its first run, but with 82 rank samples the p99 is the second-highest value, so the same version was measured again. The second run failed. **Together the two runs do not show that rank stays under 9 ms, so the version was rolled back.** Embed and rerank pass. No request was stopped by Cloudflare in any run.
- **Next:** lower the ordinary cost of a rank request (median 3–4 ms on Cloudflare, about 1 ms of it accounted for by the ranking code timed on the dev PC).
- **Rejected:** *fewer features per paper* (the four columns are all used by filters, facets or the ranker); *a cron that keeps isolates warm* (Cloudflare chooses where isolates run).

## ADR-053: The warm-up runs whole searches, on the real index
- **Status:** Accepted · 2026-12-27 (replaces the made-up model and data of ADR-051). Its first form passed the live gate of the time (p99 ≤ 9 ms); the corrected form failed it (below). ADR-055 replaces that gate.
- **Context:** With ADR-050 to 052 live, embed took 1 ms at the median and rank 3–4 ms, with a p99 of 6 ms in one run and 11 ms in the next. Timed on the dev PC as complete requests in a fresh process, the first rank request still cost 13 ms, the second 5 ms, and later ones 1.6 ms. ADR-051 had warmed the ranking functions one by one, but not the code around them: request handling, middleware, body reading, building the response and signing the rerank token.
- **Decision:** `warmUp` sends 24 made-up searches (embed, then rank) through the app's own `fetch`, on the index and ranker packed into the Worker (ADR-052). They differ in query class, filters, page size and `explain`. Global scope forbids I/O and random values, so the request is a plain object, there is no reranking key in the environment, and token signing is run by itself with a fixed nonce. Half of the searches include new papers, answered by a stand-in for D1. Without packed files (tests, local development) nothing is warmed.
- **Evidence** (dev PC, median of 9–12 fresh processes, whole request in Node):

| Warm-up | Start-up | 1st request | 2nd | 3rd | 60th |
|---|---|---|---|---|---|
| ADR-051 | 51 ms | 12.9 ms | 4.9 ms | 3.6 ms | 1.6 ms |
| 8 whole searches | 76 ms | 7.6 ms | 2.4 ms | 2.3 ms | 1.5 ms |
| **20** | 95 ms | 5.5 ms | 2.1 ms | 2.0 ms | 1.7 ms |
| 40 | 117 ms | 5.8 ms | 2.0 ms | 1.9 ms | 1.6 ms |
| 100 | 180 ms | 5.3 ms | 2.2 ms | 1.8 ms | 1.5 ms |

- **Live results** (27 December, new papers off, 20 rounds; CPU in ms, limit p99 ≤ 9; [data](results/index-1m-live-cpu.json)):

| Run | Searches | embed p50 / p99 / max (n) | rank p50 / p99 / max (n) | rerank p50 / p99 / max (n) | Failed |
|---|---|---|---|---|---|
| 1 | 400 | 1 / 4 / 7 (287) | 3 / 8 / 8 (95) | 1 / 3 / 4 (143) | 0 |
| 2 | 600 | 0 / 2 / 4 (449) | 2 / 5 / 6 (102) | not run | 0 |

  **Passed.** Both runs count together, because ADR-052's version had passed one run and failed the next: 197 rank samples, none above 8 ms.
- **With new papers** (424 in D1, 600 searches): embed 1 / **9** / 12 (434), rank 3 / 6 / 10 (186), rerank 1 / 2 / 4 (206), 0 failed. It passes, with nothing to spare on embed, whose work grows with the new papers: each isolate decodes and scores their codes. So the codes are now decoded by the runtime (`Uint8Array.fromBase64`) and the start-up searches run the embed route as well. With 6,144 new papers on the dev PC, the first embed request of a process went from 6.3 to 2.9 ms and the second from 7.4 to 4.3 ms.
- **Correction (27 December):** global scope also refuses to create a `Response`, which local development without packed files did not show. In the versions measured above, the start-up searches therefore stopped inside the first one, so those numbers are real but come from a partial warm-up. A stand-in now replaces `Response` while the searches run. `/v1/health` reports `start_up_searches`, and a deploy is rolled back if it is 0. In the packed build all 24 complete.
- **Failed with that correction** (27 December, about 550 new papers, 600 searches): embed 2 / **16** / 31 (451), rank 5 / **13** / 20 (190), rerank 2 / 5 / 12 (204), 0 failed searches. Every endpoint took about twice as long, also rerank, whose code had not changed. Rolled back to the version of runs 1 and 2, with new papers off.
- **Consequences:** + no ranking code changed, so results are the same. + a change to the route is warmed without touching the warm-up. − the start-up searches must not reach anything global scope forbids; a test checks random values, timers and warnings. − start-up grows by about 45 ms of its 1 second.

## ADR-054: Common words are looked up only in the new papers near the query
- **Status:** Accepted · 2026-12-27 (amends the match guard of ADR-022 and ADR-040).
- **Context:** The match guard skips the keyword search over new papers when the query's words are too common, to protect the 5M rows D1 may read a day. With 424 new papers live, it already skipped 3 of 6 searches for the exact title of a new paper, which then came 4th, 8th and 18th. With a full week of 6,000 papers it would skip nearly every search.
- **Measured on the live database:** the any-word query read 1,202 rows for "large language model agents" and 1,141 for "video generation diffusion models", about three per match. Requiring every word read 36 and 18.
- **Decision:** above the guard, only the 20 new papers nearest to the query vector are checked for every word of the query. The reads no longer depend on the size of the delta. Such a paper joins the keyword list only if it also has a place in the merged vector list: in a common query, having every word is weak evidence, and nothing here has been tested for letting many new papers onto the first page.
- **Consequences:** + a new paper's exact title finds it by words and by meaning. + the guard no longer turns the feature off as papers arrive. − for common words, a new paper that vector search does not find stays out. − without a query vector (budget used up, `GET /v1/search`) the step is still skipped.
- **Rejected:** *every word, over all new papers* (cheap now, but reads grow with the delta, and a common query could fill a page with new papers); *a higher guard* (at 1,200 rows a search, 4,000 searches use up the day).

## ADR-055: The CPU pass rule follows Cloudflare's own, and versions are compared side by side
- **Status:** Accepted · 2026-12-27, by the project owner. Replaces the gate of ADR-031 ("p99 ≤ 9 ms on embed and rank"). Written before any run judged by it.
- **Context:** Versions with the same ranking code passed the old gate in one run and failed it in the next. Three reasons:
  1. *The gate rested on one or two requests.* `wrangler tail` drops events above about one a second: 190 of 600 rank requests were reported, so p99 was the second-slowest. A version with exactly 1% of its requests over the limit passes such a test 43% of the time.
  2. *Runs at different times are not comparable.* In the last failed run every endpoint took about twice as long, also rerank, whose code had not changed. Cloudflare says that shared servers vary and that reruns land on the same machines ([post](https://blog.cloudflare.com/unpacking-cloudflare-workers-cpu-performance-benchmarks/)).
  3. *It measured something Cloudflare does not enforce.* The limit tolerates infrequent overruns ([limits](https://developers.cloudflare.com/workers/platform/limits/#cpu-time)) and lets unused CPU time roll over ([metrics](https://developers.cloudflare.com/workers/observability/metrics-and-analytics/)). In an independent test a Worker with a 16 ms *median* ran for 4 minutes before it was stopped ([measurements](https://dev.to/devopsdaily/cloudflare-workers-free-plan-limits-measured-1phj)). In our live runs of the 1M index, none of about 6,200 reported requests was stopped.
- **Decision:** a version may serve visitors when, on each of embed, rank and rerank:
  1. no request was stopped (error 1102, `exceededCpu`) or failed, and no search failed, over every request sent, including 5 minutes of steady load;
  2. median ≤ 5 ms and p90 ≤ 9 ms, on at least 300 reported requests;
  3. median and p90 are at most 1 ms above the live version's, measured in the same minutes (Cloudflare reports whole milliseconds).

  p99 is still reported. The candidate is deployed at 0% of traffic and reached with the [version override](https://developers.cloudflare.com/workers/versions-and-deployments/version-overrides/) header, so visitors never get an untested version. Tool: `probe:split --compare <live>,<candidate>`; the rule is `tools/eval-runner/src/cpu-gate.ts`.
- **This is looser than the old gate, and was changed after a failure.** The version rolled back on 27 December (p99 16 and 13 ms) had medians of 2 and 5 ms and p90 of 4 and 8 ms in that run, and nothing of it was stopped. The old limit was our own margin, not Cloudflare's; the results under it stay in the record.
- **Consequences:** + a result no longer depends on the hour. + a real slowdown is still caught, by rule 3. − rare slow requests are accepted. − a comparison takes about 15 to 30 minutes.
- **Problem found on first use (27 December, open):** a version at 0% of traffic is measured slower than the live one *whatever its code*. All medians and p90 are for rank, in ms, with the live version at 2 to 3 and 3 to 5 in the same minutes ([data](results/cpu-experiments.json)):

  | Version at 0% | p50 | p90 | reported |
  |---|---|---|---|
  | **control: the live version's own code, uploaded again** | 6 | 9 | 36 |
  | version of 09:41, which had 3 and 5 while it was live | 5 | 10 | 30 |
  | rolled-back version of 10:09 | 6 | 9 | 168 |
  | current code, new papers off | 5 | 7 | 34 |
  | current code, no start-up searches | 10 | 14 | 41 |
  | candidate, first 120 searches / after them | 7 / 6 | 10 / 11 | 29 / 53 |

  So rule 3 compares placement, not code, and even the live code fails rules 2 and 3 at 0%. The new papers and the complete start-up searches are not the cause of the doubling; without start-up searches it is worse. Extra traffic does not remove the difference. Why Cloudflare runs these versions slower is not known: server placement is possible, not shown. Samples are small, and the candidate's embed p90 (8, then 16 ms, control 5) needs a larger one. 
- **Trial at full traffic (27 December, approved by the owner, written before the run):** the candidate (`bd87e00f`, new papers on) serves all visitors for about 20 minutes: 400 paced searches, then 5 minutes at about 100 searches a minute. It stays only under rules 1 and 2; rule 3 is not used, because no fair second version exists. The trial ends at the first failed request, and a broken limit means rollback to `2117bb44`. Rerank cannot reach 300 reported requests today (1,000 a day per address, about 850 used): its median, p90 and failures are judged on about 100, and the rest is measured the next day, with the same consequence. Tool: `probe:split --trial <version> --steady-ms 300000`.
- **Result of the trial: failed, rolled back** (11:28 to 11:47, 976 searches, [data](results/cpu-trial.json)). No request was stopped and no search failed, also under steady load, but the rank median was 6 ms (limit 5). p50 / p90 in ms: embed 3 / 7 (527 reported), rank 6 / 9 (511), rerank 3 / 5 (49). So a new version can also be slow with all the traffic, and being at 0% is not the whole explanation. Rerank, whose code has not changed, had a median of 1 ms in this morning's fast runs and 3 here: a version seems to be in a fast or a slow state as a whole. What decides that is not known. The Worker must therefore have room for the slow state.
- **Tried, and dropped:** a compact node layout for tree scoring, scored tree by tree. Same scores, no faster than the plain loop.

## ADR-056: Daily new papers stay out of searches; they arrive with the weekly update
- **Status:** Accepted · 2026-12-27, by the project owner, after the trial of ADR-055 failed.
- **Context:** With daily papers in searches, ranking had a median of 6 ms on Cloudflare (limit 5) in a run without a single failure. The daily papers did not cause the slow state, but the version that includes them has not passed.
- **Decision:** `2117bb44` (1M papers, daily papers off) stays live and closes Phase 3. The switch is `0` in `wrangler.jsonc`. The daily job keeps collecting and embedding papers; the weekly update of Phase 4 merges them into the index (ADR-042).
- **Not chosen now:** scoring in the browser. On the dev PC it removes about 30% of the ranking time (1.50 → 1.08 ms over a process's first 20 requests), but the rerank ticket is signed over those scores and needs a new design. It is the next step if same-day papers are wanted, or if ranking needs more room.
- **Consequences:** + the live site stays as measured (rank median 2 to 3 ms). − a new paper is searchable after days instead of hours, and not before the weekly update runs (NFR-8). − the code on `main` is newer than the live version: the next deploy needs the CPU trial of ADR-055 with daily papers off.

## ADR-057: Libraries live in the browser first; suggestions combine similar-paper lists
- **Status:** Accepted · 2026-12-27. Changes FR-24 and FR-25 and the library feed of doc 06 §11.
- **Context:** Saving papers should not need an account, cost Worker requests or D1 rows, or put personal data on a server. Sign-in comes later and must be able to take over what is there.
- **Decision:**
  1. The library is kept in IndexedDB: up to 1,000 papers, 50 collections, a note per paper. `apps/web/src/lib/library/`: `library.ts` (pure operations that return the records to write), `store.ts` (storage, other tabs, blocked storage), `export.ts`, `suggest.ts`.
  2. Each record has `updatedAt`, which always increases, and a removed record leaves a marker without content for 90 days. That is what a sync needs: the latest change wins, and a removal is not undone by another device.
  3. What a paper's row shows is stored with it, so the library opens without reading the index. The full author list and identifiers are read when a paper is saved from a result row (one id-map and one doc block), or at the latest by an export.
  4. **Suggestions** add up the similar-paper lists of the 20 papers saved last, and name the saved paper each comes from. Each paper placed for the same saved paper lowers the next one's score by 20%, so that one topic does not fill the list (without it, one of four topics took 8 of 12 places). The planned mean vector is dropped: one average blurs separate interests ([kNN-Embed](https://arxiv.org/pdf/2205.06205)). No AI and no Worker request.
  5. Export as BibTeX and RIS. The index has no publication type, so conference or journal is read off the venue's name.
- **Consequences:** + private, free, and works when the Worker's quota is used up. − a browser may delete the data, and it does not follow the visitor; the page says so. − a guessed publication type can be wrong. − a paper retracted after it was saved is not marked in the list, only on its own page.
- **Left out:** public libraries (they need moderation) and saved-search feeds.

### Superseded records (summary)
- **ADR-002 / 003** (D1 shards + FTS5 for the base corpus), **007** (Workflows), **010** (Pipelines + Iceberg on R2), **011** (GROBID on Containers): valid for the paid variant, documented in [14](14-appendix-scale-up-variant.md).

## ADR-058: How Deep Search earns its place

- **Status:** Accepted, 2026-12-27. Written before any run. Results are added below.
- **Context:** Deep Search is built and switched off (ADR-043). It costs 115 to 207 neurons a run, against about 1 for a normal search. Published systems show that its parts pull in different directions: in [SPAR](https://arxiv.org/pdf/2507.15245) (tables 2 to 5) following citations raised raw recall from 0.58 to 0.77 and lowered precision from 0.29 to 0.19, and rewriting the query raised precision but could lower recall. So each part is tested, not assumed.
- **Method:**
  - The page's own `runDeepSearch` runs with `DeepSettings`, against a local copy of the site with the 1M index and Cloudflare's real models.
  - Every model answer is stored under its input: a plan by question, a grade by question and paper. Trying another setting pays only for answers not seen before. A grade can depend slightly on the other nine papers in its call; spike 09 measured that effect as small (AUC 0.847 against 0.857). On the held-out questions the chosen setting runs once with nothing stored beforehand, exactly as for a visitor.
  - A run with a failed step is repeated, not scored. Failures are counted and reported.
  - The list scored is the list shown: up to 50 papers, without those graded unrelated.
- **Grades:** Qwen3-8B on the PC (ADR-035) grades every ungraded paper in either system's top 50, because counting unknown papers as wrong punishes the newer system ([Abbasiantaeb et al.](https://arxiv.org/pdf/2405.05600)). Clef-Flash grades inside Deep Search and Qwen judges it, so no model marks its own work. The site's ranker did learn from Qwen's grades, which can only favour the baseline. LitSearch's human-made labels are the independent check.
- **Choice, on 40 of the 129 judged development questions** (drawn by seed 58):
  1. One round: 0, 2 or 4 sub-searches, with and without citations.
  2. The winner with a second round: when fewer than 10 or 20 papers are good, or always.
  - Rule: the setting that costs fewest neurons among those within 0.005 nDCG@10 and 0.01 R@50 of the best on each. If none is that close on both, nDCG@10 decides, since it describes the first page.
- **Ship gate, once, on all 112 held-out questions,** against what visitors get now (ranker plus reranker, first 50):
  - nDCG@10 and R@50 may each be at most 0.01 lower.
  - At least one is significantly higher: paired randomisation, Holm over the two, p < 0.05.
  - 95% of runs finish within 60 s.
  - Recall counts papers graded 2 or 3. The questions were used in earlier ranking tests; Deep Search has never seen them.
- **LitSearch, once,** on 100 questions drawn by seed 58, with rows for sub-searches, citations, grading and the second round. Reported whatever it says; it decides nothing.
- **Budget:** at most 4,500 neurons a UTC day, so the live site keeps the rest of the free 10,000.
- **If it fails:** it stays off. One simpler variant may be proposed to the owner; the held-out questions are not used for tuning.

## ADR-059: Ask mode's checker is tested on expert-labelled claims before Ask is built

- **Status:** Accepted, 2026-12-27. Written before any run.
- **Context:** Ask mode (doc 16 §7) writes a short answer from abstracts, and a second model removes every sentence its cited abstract does not support. The answer is only as honest as that checker, and generated citations are often wrong even when the right papers were found ([VeriCite](https://aclanthology.org/2026.bionlp-1.62/)). So the checker is tested first, and Ask is built only if it passes and Deep Search passes ADR-058.
- **Data:** [SciFact](https://github.com/allenai/scifact): expert-written claims, each with cited abstracts labelled as supporting it, contradicting it, or neither. Claims are CC BY 4.0 and abstracts ODC-By 1.0. The official test labels are not public, so 300 pairs drawn by seed 58 from the training claims are for tuning, and all 340 pairs of the development claims are the test.
- **Checker:** Clef-Flash through `apps/worker/src/deep/check.ts`, the same prompt the site would use: one call per abstract, up to 3,000 characters. Two forms are compared on the tuning pairs: a choice between supports, contradicts and silent, and a yes/no question. The threshold accepts the most supported claims at 95% precision; the form that accepts more is chosen.
  - GLM-4.7-Flash was planned as a second candidate. It writes the answers, so it would check its own work. It is only tried, on the tuning pairs, if neither Clef form reaches the aim.
- **Gate, once, on the 340 test pairs:** at least 90% of accepted claims are supported, the lower 95% bound (Wilson) is at least 85%, and at least half of the supported claims are accepted. An accepted claim that the abstract contradicts counts as an error like any other.
- **Limits:** the claims are biomedical and written by people, while Ask's sentences are about computer science and written by a model. A second test on real answers follows if Ask is built (doc 16 §7).

## ADR-060: The load test sends at a fixed rate, and what it must show

- **Status:** Accepted, 2026-12-27. Written before any run.
- **Context:** A test that waits for each answer before sending the next search slows down with the server and hides the problem ([k6: open and closed models](https://grafana.com/docs/k6/latest/using-k6/scenarios/concepts/open-vs-closed/)).
- **Decision:** `apps/web/scripts/load.ts` starts searches at a fixed rate through the web app's own search code and times each from the moment it was due. A visit is three searches with a freshly opened index. Reranking is left out, so the run costs only query vectors.
- **Rate:** 2 searches a second for 10 minutes (1,200 searches, 2,400 Worker requests, 2.4% of the free day). A search takes two requests and one address may send 300 a minute (ADR-045), so this is the most one computer can test. The plan's 4 a second would only have tested the limit.
- **Pass:** no failed search or request; 95% of a visit's later searches show results within 1.5 s; 95% of each kind of server request finish within 600 ms (NFR-2). First searches are reported apart. Processor time is judged by ADR-055, not here.
- **Order:** on this PC first. The live run needs the owner's yes.
- **Local result, 2026-12-27** (`load-local.json`): 1,200 searches, none failed. Later searches of a visit: p50 513 ms, p95 876 ms. Ranking requests: p95 64 ms. **The run misses the rule on one line:** query vectors have a p95 of 616 ms against 600. It was first put down to this PC's connection to Workers AI; the live run below shows that was wrong.
- **Change before the live run, 2026-12-27:** a 15-second try from the owner's connection (about 6.5 MB/s) timed out on index files, because two searches a second download about that much. One file at a time took 0.1 to 0.8 s, so the line was the limit and not the site. The live run therefore reads the index files from an identical copy on disk (`--files`) and sends only the server requests to the live site. It tests the Worker, D1 and Workers AI under load, not Cloudflare's file delivery. The limits stay the same.
- **Live result, 2026-12-27** (`load-live.json`): 1,200 searches, none failed and none degraded. Later searches: p50 617 ms, p95 809 ms, without file downloads. Rank: p95 51 ms. **It misses the same line: query vectors have a p95 of 726 ms against 600.** The load is not the cause: twelve new queries sent one at a time to the idle site took 0.53 to 0.69 s, of which 0.43 to 0.58 s was spent on the server waiting for the model. Repeated queries come from the cache in 0.1 s.
- **Consequence:** the limit of NFR-2 is missed for the vector of a new query, at any load, and the model's answer time is not ours to change. The page already shows keyword results first when the vector is late (ADR-031). The limit is not raised; the miss is stated in doc 02 and the report.

## ADR-061: The weekly merge fits GitHub's machine at 1M papers

- **Status:** Accepted, 2026-12-27. Answers the open points of ADR-042 on memory, time and files. It has still not run on GitHub.
- **Context:** The merge had only been rehearsed on the 98,821-paper sample. GitHub's free machine has 16 GB of memory, 14 GB of disk, 4 cores and no GPU, and stops a job after 6 hours. Our targets, set in the plan: 12 GB, 12 GB, 4 hours, under 19,000 files.
- **Method:** `tools/rehearse-weekly.py` runs the workflow's own commands on the full corpus and the papers waiting in the live D1. It starts from only the files a data release would hold, on four cores, without the GPU, and samples the memory of all processes four times a second. It never writes to D1 and does not deploy.
- **Result** (`weekly-rehearsal.json`), after the fixes below:

| Step | Time | Peak memory |
|---|---|---|
| Merge 672 papers | 64 s | 7.2 GB |
| Clusters, features, similar papers | 477 s | 8.7 GB |
| Index build | 815 s | 2.0 GB |
| Quality gate | 10 s | 0.9 GB |
| Assemble the site | 10 s | under 0.1 GB |
| **Total** | **23 min** | **8.7 GB** |

  Disk peaked at 9.7 GB, and the site has 15,921 files. LitSearch R@20 went from 0.546 to 0.550 and nDCG@10 from 0.354 to 0.351, inside the allowed 0.02. In the built site, 30 of 30 randomly drawn new papers came first for their own title. This PC's cores and disk differ from GitHub's, so the times are a guide.
- **What it found, and the fixes:**
  1. *The build crashed.* A new arXiv paper has arXiv's field but takes its subfield from OpenAlex, so "Mathematics" could get "Artificial Intelligence" (171 of the first 648 papers). The index stores a field through its subfield and refused. Field and subfield are now merged as one value, and the dictionary numbers (field, subfield) pairs, which also covers papers with only a field and names used in two fields. The numbers of the live index do not change.
  2. *The quality gate had no reference* for the 1M index and would have stopped with an error. `rpde weekly reference` has now been run on it.
  3. *Memory was 12.5 GB*, because converting the k-means sample held four copies of it. It is converted in blocks now; every output file is identical.
  4. *A version number could name two builds.* "Live + 1" repeats after a rollback, and browsers cache `/idx/vN` forever. The number now comes from the workflow run and attempt.
  5. *Disk:* the workflow deletes finished inputs before the deploy step.
- **Vector drift:** none can build up, because every merge clusters all vectors again. The planned weekly drift check is dropped; the build gate (10@100 of at least 0.80, now 0.929) already covers it.
- **How long the file limit lasts:** about 13.5 files are added per 1,000 papers (three block files per 512 papers, one cluster per 460, 5.4 word packs). The 3,160 files left hold about 235,000 papers: some 42 weeks of arXiv papers alone (5,600 a week), or 22 weeks if the 5,000 journal papers a week are all used. ADR-062 extends this.
- **Not covered:** the purge, the intake, the release upload and the deploy itself. The first two were rehearsed on the sample (ADR-042).
- **Backlog:** collection started at 28 November, so about four weeks of papers arrive at once. The `embed_delta` budget (900 neurons a day) embeds about 1,600 papers a day and about 800 new ones appear, so the backlog clears in roughly four weeks. Each merge takes what is ready.

## ADR-062: The D1 clean-up can be repeated, and the index ships only files the app reads

- **Status:** Accepted, 2026-12-27. Replaces the purge of ADR-042 and the autocomplete files of doc 04 §12.
- **Context (clean-up):** After a weekly deploy, the merged papers are removed from four places in D1: the table, its text index, the packed vector codes and a counter. ADR-042 sent this as one set of statements and assumed that it runs as one transaction. Cloudflare promises that for `batch()` inside a Worker, not for `wrangler d1 execute`. A stop in the middle could leave the text index and its table disagreeing for good, and a second run was refused.
- **Decision (clean-up):**
  1. *A trigger* (migration 0006) removes a paper's text-index entry in the same statement that deletes the paper.
  2. *Every statement is safe to repeat.* Provisional ids are never reused, so "id up to the last merged one" always names the same papers. The packed codes are cut to the papers that stay, which gives the same result before, during and after the deletes. The counter is recounted, not decremented.
  3. *Batches of 500 papers*, so a stop or the daily write limit costs one batch.
  4. *The live site is asked first.* Nothing is removed unless it serves the merged version with the expected number of papers.
- **Evidence:** a test stops the clean-up at every statement, adds a new paper as the daily job would, and runs it again: the table, text index, codes and counter agree each time. On Cloudflare's local D1 engine, 1,200 of 1,300 papers were removed in two runs with a stop in between, and the text index passed its integrity check. It has not run on the live database.
- **Context (files):** Cloudflare allows 20,000 files per version. The builder wrote 1,047 autocomplete files (14 MB) that no code reads.
- **Decision (files):** the builder no longer writes them. The format stays specified, for a future autocomplete that would earn its files.
- **Effect:** in the sample index, the autocomplete files are gone and every other file is identical. At 1M papers this leaves about 4,200 free files instead of 3,160, or about 310,000 more papers instead of 235,000: some 55 weeks of arXiv papers alone, or 29 with 5,000 journal papers a week.
- **Not done:** 1,024 papers per file would free about 3,000 files more, but a paper page would then load 729 KB instead of 365 KB (`storage-blocks.json`). It is kept for when the limit gets close.
- **Consequence:** the change reaches visitors with the next index build. The live v5 still has the files.

## ADR-063: Excluded phrases in all their spellings, checked again on the page

- **Status:** Accepted, 2026-12-27.
- **Context:** `-"deep learning"` still showed papers about "deep learning-based" methods, because a hyphenated word is one word to the index. Reading the code turned up three more faults. `-"graph neural network"` removed every paper with "neural network". `-"internet of things"` removed nothing, because the stopword leaves no word pair. `-self-supervised` removed every paper with "self". And doc 04 called exclusions exact, which is false for common phrases: the index keeps the 20,000 strongest postings of a term.
- **Measured** by scanning the text of all 1,044,636 papers. "-based" is 93% of the hyphenated endings of five common phrases (first 400,000 papers).

| Excluded | Papers with it | Caught by the index, old spelling only | Now |
|---|---|---|---|
| "deep learning" | 79,798 | 25% | 39% |
| "neural networks" | 118,937 | 17% | 19% |
| "graph neural network" | 8,135 | (removed all of "neural network") | 28% |
| "internet of things" | 29,969 | 0% | 34% |
| self-supervised | 9,475 | (removed all of "self") | 99.9% |

- **Decision:**
  1. *Groups of terms* (`packages/query-parser/src/exclude.ts`). A paper is excluded when it has every term of a group. A phrase gives its plain form, its "-based" form and, for two words, the hyphenated one. The words and pairs that a phrase needs must all be present.
  2. *The page checks what it shows.* Rows whose title or snippet contain an excluded phrase are left out, and a line says how many. This covers what a pruned list misses, using text that is already loaded. A page can therefore have fewer than 20 rows.
  3. *It says when it cannot be sure.* A pruned list now sets `partial-exclusion`.
- **Not covered:** a paper with a very common phrase only deep in its abstract can still appear. The API (`GET /v1/search`) returns no card text for papers in the index, so its callers do not get the second check. A word pair in fewer than 10 papers is not in the index, so only the second check applies.
- **Also in this change:** titles typed in capitals and venues typed in lower case are shown in normal case (`apps/web/src/lib/display-text.ts`): 13,000 titles and 16,000 papers' venues. The stored text, exact-title matching and exported titles do not change. The spelling of acronyms comes from the corpus itself (`tools/word-forms/build.py`). An acronym that it does not list and that has a vowel is shown as a word ("BiBERT" becomes "Bibert").

## ADR-064: Page structure: a visible search box, a figure of real citations, labelled footer groups

- **Status:** Accepted, 2026-12-27.
- **Context:** the owner found the header, footer and options weak and the right side of the home page useless. It listed raw identifiers and a technical note. The footer was one licence sentence, and the header showed the index version to people who came to search. Colours and fonts stay.
- **Basis:** Nielsen Norman Group on [search boxes](https://www.nngroup.com/articles/search-visible-and-simple/), [placeholders](https://www.nngroup.com/articles/form-design-placeholders/), [home pages](https://www.nngroup.com/articles/homepage-design-principles/) and [footers](https://www.nngroup.com/articles/footers/), and the front pages of Semantic Scholar, arXiv and PubMed.
- **Decision:**
  1. *Search box:* a bordered field with a button, on every page. Hints stand outside the field.
  2. *Home page:* says what is searched and how much. Beside it, nine well-known papers with an arc for each citation between them. The arcs were read from index v5. BERT's citation of the Transformer is missing from the source data, so it is not drawn. Below, 24 subject searches.
  3. *Results:* filters in force are shown above the results, each with its own remove button. Sorting sits beside the results. A field filter with one choice is hidden.
  4. *`/help`:* states what each operator does. `title:`, `author:` and `venue:` raise matching papers and do not filter; only `-`, `year:` and `type:` leave papers out.
  5. *Footer:* labelled groups, the paper count, index version and build date.
- **Consequence:** the figure is fixed in the code (`Lineage.tsx`). If a later index loses one of the nine papers, its link breaks.

## ADR-065: Second live trial: new page structure, saved papers and search fixes

- **Status:** Accepted, 2026-12-27, approved by the project owner. Written before the run.
- **Context:** saved papers, the exclusion and title fixes (ADR-063) and the page structure (ADR-064) are finished but not live. The Worker code changed too, so the version has to be measured, and a version cannot be measured fairly without visitors (ADR-055).
- **Decision:** version `1c92aee4` (commit `cddba4f`, new papers off) serves all visitors on 28 December from 05:05 local time, just after the daily allowances reset: 400 paced searches, then 7 minutes at about 100 searches a minute, with a rerank at most every 2.1 seconds.
  1. *It stays* if no request was stopped or failed, no search failed, and embed, rank and rerank each have a median of at most 5 ms and a p90 of at most 9 ms. These are rules 1 and 2 of ADR-055, unchanged.
  2. *It goes back* to `2117bb44` at the first failed request, at any broken limit, if the measurement itself fails, or if the ten demo steps do not pass on it afterwards in two attempts.
  3. If an endpoint has fewer than 300 reported requests but no limit is broken, the version stays and the report says which endpoint is short.
- **Moved forward, before the run:** the owner asked for the trial on the evening of 27 December instead. This address has used up its 1,000 reranks for the day, so tonight judges embed and rank, the two that failed or came close before, and the demo steps, which also pass on the old version without reranking. Rerank is measured on the live version after the reset at 05:00, with the same limits and the same consequence.
- **Not included:** migration 0006. Only the weekly clean-up needs it, and that is not switched on.
- **Result: passed, the version stays live** (27 December, 21:57 to 22:19, 1,313 searches, [data](results/cpu-trial-2.json)). No request was stopped and no search failed. p50 / p90 in ms: embed 0 / 1 (569 reported), rank 2 / 4 (584). All ten demo steps passed. Rerank was measured the next morning, below. The trial of ADR-055 measured 6 / 9 for rank. New papers were on then and off now, and that trial may also have run in Cloudflare's slow state, so the difference does not show what the new code costs.
- **Rerank, after the reset: no limit broken, the version stays live** (28 December, 09:26 to 09:43, 400 searches and 389 reranks, [data](results/cpu-trial-2-rerank.json)). No request was stopped and no search failed. p50 / p90 in ms: rerank 2 / 3, embed 1 / 2, rank 4 / 6. Cloudflare reported 264 of the reranks and 288 of the rank requests, fewer than the 300 the rule asks for, so rule 3 applies. Rank had enough reports the evening before; rerank stays short. All ten demo steps passed again, now with reranking.
