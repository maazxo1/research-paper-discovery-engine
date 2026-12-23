# 01 — Research Report: How Production Paper-Discovery Engines Work

**Project:** Research Paper Discovery Engine (RPDE)
**Date:** 2026-12-22
**Purpose:** Survey prior art (production systems, open-source projects, research papers, benchmarks) and extract the concrete techniques this project adopts. Every major design decision in [03-architecture.md](03-architecture.md) traces back to a finding here.

---

## 1. Executive summary

Every serious paper-search system we studied separates **cheap, high-recall candidate generation** from **expensive, high-precision re-ranking**, and enriches text relevance with **citation-graph signals**. The state of the art in 2025–2026 has four layers:

1. **Hybrid first-stage retrieval.** Lexical (BM25) plus dense (embedding) retrieval, fused with Reciprocal Rank Fusion (RRF). BM25 is strong on exact acronyms and technical terms. Dense retrieval handles paraphrase and conceptual questions.
2. **Learned re-ranking.** A gradient-boosted Learning-to-Rank (LTR) model over cheap features (Semantic Scholar's production approach), optionally followed by a cross-encoder or LLM re-ranker over a small top-k.
3. **Graph intelligence.** Citation counts, time-aware PageRank (CiteRank), co-citation and bibliographic coupling (Connected Papers' approach), and citation-following during search (Ai2 Paper Finder).
4. **Agentic search.** An LLM decomposes a complex question into sub-queries, runs several retrieval flows, follows citations and judges relevance (Ai2 Paper Finder / Asta, Scholar QA).

RPDE implements all four layers on Cloudflare's edge platform **at zero cost**, with an offline batch tier on free compute for the heavy work. See [03](03-architecture.md).

---

## 2. Production systems studied

### 2.1 Semantic Scholar search (Allen Institute for AI)
- **Architecture:** A query goes to Elasticsearch over about 190M papers. The **top 1,000** candidates are re-ranked by a **LightGBM ranker with a LambdaRank objective**. The authors chose GBDT over deep models because it is fast to train, fast to evaluate and easy to deploy at scale.
- **Features:** n-gram (up to length 7) matches of the query against each paper field, plus quality and recency signals. The reranker is open-sourced as `allenai/s2search`.
- **What we adopt:** two-stage retrieve → LTR, GBDT LambdaRank, per-field match features. Because GBDT inference is just tree traversal, it **can run inside a Worker** with no GPU.
- Sources: [AI2 blog — Building a Better Search Engine for Semantic Scholar](https://blog.allenai.org/building-a-better-search-engine-for-semantic-scholar-ea23a0b661e7), [github.com/allenai/s2search](https://github.com/allenai/s2search), [Semantic Scholar Open Data Platform paper (arXiv 2301.10140)](https://arxiv.org/abs/2301.10140)

### 2.2 Ai2 Paper Finder / Asta (agentic search)
- An LLM-powered literature search system that **imitates how a researcher hunts for papers iteratively**. A query planner decomposes the request, several search sub-flows run (specific-paper lookup and semantic search), the system **follows citations**, and an **LLM judges the relevance** of each candidate and explains why it matters. It has a fast default mode and an "extensive" mode.
- Scholar QA (arXiv 2504.10861) describes a related pipeline: query decomposition and rephrasing → dense + sparse retrieval → filters → passage search → LLM synthesis.
- **What we adopt:** a **Deep Search mode** built on Cloudflare Workflows: decomposition, multi-flow retrieval, citation expansion, LLM relevance judgement with explanations. It is kept separate from the low-latency standard path.
- Sources: [Ai2 Paper Finder blog](https://allenai.org/blog/paper-finder), [Scholar QA (arXiv 2504.10861)](https://www.arxiv.org/pdf/2504.10861), [Asta](https://allenai.org/blog/asta)

### 2.3 Connected Papers (graph-based discovery)
- Builds a similarity graph around an origin paper from **co-citation** (two papers cited together) and **bibliographic coupling** (two papers that share references). It analyses about 50,000 papers and keeps the few dozen with the strongest connections, then draws them with a force-directed layout. It is explicitly *not* a citation tree: papers that never cite each other can be close.
- **What we adopt:** precomputed `similar_papers` that blends co-citation, coupling and embedding similarity, plus an interactive local graph view.
- Sources: [Connected Papers — About](https://www.connectedpapers.com/about), [launch post](https://medium.com/connectedpapers/announcing-connected-papers-a-visual-tool-for-researchers-to-find-and-explore-academic-papers-89146a54c7d4)

### 2.4 Other hybrid systems (reference implementations)
| Project | Technique worth noting |
|---|---|
| [litgraph](https://github.com/kl-demi/litgraph) | Vector index + full-text index + citation traversal in one store (ArcadeDB). arXiv papers enriched with Semantic Scholar citations. |
| Cito | Hybrid over the S2 corpus with **RRF + cross-encoder reranker**. This is our standard-mode pipeline. |
| [Meilisearch Paperscope](https://meilisearch.com/docs/resources/demos/paperscope) | Hybrid keyword + semantic search over arXiv, enriched with S2 citation counts. |
| [paper-search (PyPI)](https://pypi.org/project/paper-search/) | Federates OpenAlex + Semantic Scholar + Unpaywall and merges by DOI, which illustrates the cross-source deduplication problem. |
| [Academic Research Copilot](https://dev.to/aashish079/building-the-academic-research-copilot-from-arxiv-to-semantic-search-in-minutes-21bc) | Vector search + metadata filters (author/year/category) with a lexical fallback. |

---

## 3. Research findings by sub-problem

### 3.1 Hybrid retrieval and fusion
- **RRF:** `score(d) = Σ_r w_r / (k + rank_r(d))`, with **k = 60** as the standard constant. It uses ranks, not raw scores, so no normalisation is needed between BM25 (unbounded) and cosine (bounded). Weighted variants exist (NoveltyScope uses per-retriever weights, default 1).
- **Evidence:** Elastic reports RRF improving average nDCG@10 by **18% over BM25 alone**. A 2026 Dictyostelium literature benchmark uses BM25 + dense → RRF → cross-encoder → fuse again, which is our exact pattern.
- **Caveat:** "The Fusion Tax" (arXiv 2610.30612) analyses when hybrid retrieval *hurts*, typically when one retriever is much weaker for a query class. **Implication:** we tune fusion weights per query type (navigational / keyword / natural-language) and run ablations ([08-evaluation-plan.md](08-evaluation-plan.md)).
- Sources: [ISLE (arXiv 2512.12760)](https://arxiv.org/pdf/2512.12760), [Hitchhiker's Guide to Agentic AI (arXiv 2606.24937)](https://arxiv.org/pdf/2606.24937), [NoveltyScope (arXiv 2610.22703)](https://arxiv.org/pdf/2610.22703), [Dictyostelium benchmark (arXiv 2610.03130)](https://arxiv.org/pdf/2610.03130), [Elastic hybrid blog](https://www.elastic.co/es/blog/improving-information-retrieval-elastic-stack-hybrid), [Fusion Tax (arXiv 2610.30612)](https://arxiv.org/pdf/2610.30612), [BioASQ 14B hybrid (arXiv 2609.04999)](https://arxiv.org/pdf/2609.04999)

### 3.2 Lexical retrieval: BM25 vs learned sparse
- BEIR nDCG@10 for BM25 → SPLADE: TREC-COVID 0.656 → 0.711, SciFact 0.665 → 0.699, SCIDOCS 0.158 → 0.159. Learned sparse helps a little on scientific text, but not dramatically.
- **Decision:** BM25F with **precomputed, quantised impacts in our own static inverted index** (global IDF, see [04](04-storage-and-index-format.md) §7). D1 FTS5 is used only for the small delta segment. SPLADE stays a "future work" ablation (it needs learned query expansion at query time).
- Sources: [Brewing BEIR (arXiv 2306.07471)](https://arxiv.org/pdf/2306.07471), [SPRINT (arXiv 2307.10488)](https://arxiv.org/pdf/2307.10488)

### 3.3 Dense embeddings for scientific text
- **SPECTER / SPECTER2** (Allen AI): document embeddings trained on the **citation graph**, so papers that cite each other embed nearby. SPECTER2 adds task-format adapters (proximity, ad-hoc query, classification, regression) and is evaluated on **SciRepEval** (with SciDocs as a subset). It is best for **paper → paper similarity**.
- General-purpose embedders available **on Workers AI**, so query-time embedding can run at the edge:
  - `@cf/qwen/qwen3-embedding-0.6b`: 1024-dim, up to 4,096 input tokens, instruction-aware.
  - `@cf/baai/bge-m3`: 1024-dim, multilingual (100+ languages), $0.012 / M input tokens.
  - `@cf/google/embeddinggemma-300m`: 768-dim, low-latency.
  - `@cf/baai/bge-reranker-base`: cross-encoder reranker.
- **LitSearch** finding: modern dense retrievers beat BM25 by **24.8 points absolute in recall@5** on literature-search questions, and LLM re-ranking adds another **4.4%**.
- **Decision:** (a) a query→paper index using a Workers AI embedder, picked by a bake-off on our dev set (Phase 2) and served from our IVF index. (b) A separate paper→paper SPECTER2 index (precomputed offline) for "similar papers" (Phase 3).
- Sources: [SPECTER (ACL 2020)](https://aclanthology.org/2020.acl-main.207), [SPECTER2 repo](https://github.com/allenai/SPECTER2), [SPECTER2 blog](https://allenai.org/blog/specter2-adapting-scientific-document-embeddings-to-multiple-fields-and-task-formats-c95686c06567), [SciRepEval (arXiv 2211.13308)](https://web3.arxiv.org/pdf/2211.13308v3), [Workers AI bge-m3](https://developers.cloudflare.com/ai/models/%40cf/baai/bge-m3/index.md), [Workers AI new models 2026-04](https://developers.cloudflare.com/changelog/post/2026-04-09-new-workers-ai-models/), [EmbeddingGemma on Workers AI](https://developers.cloudflare.com/changelog/post/2025-09-05-embeddinggemma/index.md), [Qwen3 Embedding paper](https://arxiv.org/pdf/2506.05176), [LitSearch (arXiv 2407.18940)](https://arxiv.org/abs/2407.18940)

### 3.4 Query expansion: HyDE
- **HyDE** (Gao et al., ACL 2023): an LLM writes a *hypothetical* abstract that answers the query, and we search with its embedding. The dense bottleneck filters out hallucinated detail. This helps long natural-language questions. On TREC-COVID it **did not beat BM25** (reported 59.3 vs 59.5), so it should be applied selectively.
- **Decision:** HyDE only in Deep mode and for queries classified as "natural-language question", inside DeepSearchDO (cached per run).
- Sources: [HyDE (arXiv 2212.10496)](https://arxiv.org/abs/2212.10496), [ACL Anthology](https://aclanthology.org/2023.acl-long.99)

### 3.5 Citation-graph ranking
- Plain PageRank on citation graphs **favours old papers**, because citations only point backwards in time. **CiteRank** (Walker et al.) teleports to recent papers with a probability that decays exponentially with age (time constant τ). It measures "relevance to current research" rather than "lifetime achievement". Later work (rescaled PageRank, FutureRank, bias-free time-aware PageRank) shows the bias is only partly removed.
- **Decision:** compute **PageRank, CiteRank and age-rescaled citation percentiles** offline. All three become LTR features, and the model learns how to weight them. We do not hard-code one "importance" score.
- Sources: [Promise and Pitfalls of PageRank on citation networks (arXiv 0901.2640)](https://arxiv.org/pdf/0901.2640), [Time-balanced centrality (arXiv 1608.08414)](https://arxiv.org/pdf/1608.08414), [Short-term impact ranking (arXiv 2006.00951)](https://arxiv.org/pdf/2006.00951), [Network-based ranking challenges (arXiv 2005.14564)](https://arxiv.org/pdf/2005.14564), [Fiala 2012](https://ideas.repec.org/a/eee/infome/v6y2012i3p370-388.html)

### 3.6 Entity resolution: authors and duplicate papers
- **S2AND** (AI2): author-name-disambiguation benchmark plus a model. It clusters author signatures with agglomerative clustering (average linkage, one tuned threshold) and reaches about 90% B³ F1, versus 78.4% for the previous S2 system.
- **Decision:** rely on OpenAlex's author IDs (already disambiguated) for v1. Implement **paper-level deduplication** ourselves, because preprint and published versions, and DOI vs arXiv records, must be merged. We document S2AND as the reference method and as a stretch goal.
- Sources: [S2AND (arXiv 2103.07534)](https://arxiv.org/abs/2103.07534), [github.com/allenai/S2AND](https://github.com/allenai/S2AND)

---

## 4. Data sources

| Source | What it gives us | Access | License / terms | Role in RPDE |
|---|---|---|---|---|
| **OpenAlex** | Works, authors, institutions, venues, **topics (domain→field→subfield→topic)**, `referenced_works`, `related_works`, abstracts as an inverted index | Free **S3 snapshot** (quarterly, JSONL and Parquet). REST API needs an API key and works on a daily usage budget (changed in 2026). | CC0 | **Backbone corpus** + citation graph |
| **arXiv** | Freshest preprints (daily) | **OAI-PMH** at `export.arxiv.org` (preferred for bulk metadata). PDFs/source in requester-pays S3 (~9.2 TB). | Metadata CC0. Per-paper licences vary for full text. | Daily freshness feed |
| **Semantic Scholar (S2AG)** | Citation contexts and intents, "influential citation" flags, **SPECTER2 embeddings (768-d, 120M+)** | Datasets API (API key, ~1 req/s) | API licence requires attribution. Check per-dataset licence before redistributing. | Optional enrichment (Phase 3) |
| Crossref / Unpaywall | DOI metadata, open-access PDF links | REST API | Open metadata | Optional OA link enrichment |

Notes from research:
- OpenAlex ships **no plaintext abstracts** (legal reasons), only `abstract_inverted_index`, which must be reconstructed. Topics replaced the deprecated Concepts taxonomy, and each work has up to 3 topics.
- OpenAlex default API corpus is about 320M+ works. The snapshot contains more (the expansion corpus). Counts differ between help pages, so **verify at download time**.
- Sources: [OpenAlex snapshot](https://help.openalex.org/access/snapshot/), [download tutorial](https://help.openalex.org/tutorials/download-the-snapshot/), [OpenAlex auth/API keys](https://developers.openalex.org/api-reference/authentication), [Work attributes](https://help.openalex.org/data/works/attributes/), [arXiv bulk data](https://info.arxiv.org/help/bulk_data.html), [arXiv S3](https://info.arxiv.org/help/bulk_data_s3.html), [S2 datasets](https://api.semanticscholar.org/datasets/v1/release/latest), [S2 API licence](https://semanticscholar.org/product/api/license)

---

## 5. Evaluation benchmarks available

| Benchmark | Task | Fit |
|---|---|---|
| **LitSearch** (Princeton, EMNLP 2024) | 597 expert-checked literature-search questions over S2ORC (ML/NLP) | **Primary.** Matches our CS-focused corpus. |
| **SciRepEval / SciDocs** | Embedding quality: proximity, citation prediction, classification | Evaluating the similar-papers feature |
| BEIR TREC-COVID / SciFact | Biomedical ad-hoc retrieval and claim verification | Optional, if we add a biomedical slice |
| **Self-built citation-context set** | Citation sentence → cited paper (the same method LitSearch used for its question generation) | Unlimited, corpus-specific training and eval data for LTR |

Sources: [LitSearch repo](https://github.com/princeton-nlp/litsearch), [SciRepEval](https://web3.arxiv.org/pdf/2211.13308v3), [BEIR resources (arXiv 2306.07471)](https://arxiv.org/pdf/2306.07471)

---

## 6. Platform research: Cloudflare constraints that shape the design

> **Update (2026-12-22):** the project adopted a **$0 constraint**. The binding limits are now the **Workers Free** tier: 100k requests/day, 10 ms CPU per invocation, static assets 20k files × 25 MiB (free, unlimited requests), D1 5 GB with 100k rows written/day, Workers AI 10k neurons/day, Vectorize Free 5M stored dimensions. As a result the current architecture ([03](03-architecture.md)) serves a **custom static index** instead of D1 shards + Vectorize. The table below records the managed-service limits researched for the scale-up variant ([14](14-appendix-scale-up-variant.md)).

| Service | Key limits (verify at build time; several changed during 2026) | Design consequence |
|---|---|---|
| **D1** (SQLite) | **10 GB per database** (paid; cannot be raised). Cloudflare recommends scaling out across many smaller databases. **FTS5 supported.** Global **read replication** through the Sessions API with bookmarks gives sequential consistency. | **Horizontal sharding** of the catalog across N D1 databases. BM25 by scatter-gather. Read replicas for global latency. |
| **Vectorize** | Up to 1,536 dims (fixed at creation). **10M vectors per index** on the limits page, and a 2026-08 changelog says **20M**. topK ≤ **100** without metadata and ≤ **50** with values/metadata. **≤10 metadata indexes** per index, which must be created **before** inserts. 10 KiB metadata per vector. | One 1024-d index fits millions of papers. Metadata indexes (year, field, type, OA) are declared up front. Candidates are fetched in two passes. |
| **Workers AI** | Embeddings (qwen3-embedding, bge-m3, embeddinggemma), reranker (bge-reranker-base), LLMs with **JSON mode / function calling** (gpt-oss-120b/20b, Llama 3.3 70B, Qwen3, Gemma 4) | Query embedding, cross-encoder and query understanding all run at the edge. |
| **Queues** | Batch up to 100 messages, 128 KB per message (verify) | Embedding and indexing fan-out |
| **Workflows** | Durable multi-step execution, up to 25,000 steps per instance (2026), up to 1 GB persisted state (paid) | Bulk load orchestration, daily sync, Deep Search agent |
| **R2** | Object storage, no egress fees | Raw snapshot staging, precomputed artefacts, model files |

Sources: [D1 limits](https://developers.cloudflare.com/d1/platform/limits), [D1 SQL statements (FTS5)](https://developers.cloudflare.com/d1/reference/sql-statements), [D1 read replication](https://developers.cloudflare.com/d1/best-practices/read-replication/), [Vectorize limits](https://developers.cloudflare.com/vectorize/platform/limits), [Vectorize 20M changelog](https://developers.cloudflare.com/changelog/post/2026-08-04-index-capacity-20-million/), [topK 50 changelog](https://developers.cloudflare.com/changelog/post/2026-03-16-topk-limit-increased-to-50/), [Vectorize metadata filtering](https://developers.cloudflare.com/vectorize/reference/metadata-filtering/index.md), [Workers AI JSON mode](https://developers.cloudflare.com/workers-ai/json-mode/), [gpt-oss-120b](https://developers.cloudflare.com/workers-ai/models/gpt-oss-120b), [Workflows limits](https://developers.cloudflare.com/workflows/reference/limits), [Workflows limits raised 2026-04](https://developers.cloudflare.com/changelog/post/2026-04-15-workflows-limits-raised/), [Queues limits](https://developers.cloudflare.com/queues/platform/limits)

---

## 7. What makes this "advanced" (contribution summary)

1. **Three-stage ranking cascade** (hybrid RRF → GBDT LTR evaluated inside a Worker → adaptive cross-encoder), as used by production engines, instead of "embed + cosine".
2. **A custom storage engine served from a CDN:** an impact-ordered inverted index with quantisation and static pruning, an IVF vector index with binary codes scored asymmetrically against the float query, a columnar attribute store, a CSR citation graph, and an LSM-style delta + compaction. All of it runs under hard free-tier budgets (10 ms CPU, 20k files, 10k neurons/day).
3. **Citation-graph analytics** (PageRank, CiteRank, co-citation, coupling) computed offline with DuckDB and sparse linear algebra, then served as features.
4. **Agentic Deep Search** on durable workflows, with LLM relevance judgements and explanations.
5. **Rigorous evaluation:** LitSearch plus a self-generated citation-context benchmark, ablations for every stage, and latency SLOs.
6. **Incremental ingestion** with entity resolution (DOI / arXiv / fuzzy title) and idempotent upserts.
