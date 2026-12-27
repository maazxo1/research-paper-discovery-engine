# 12 — Advanced Techniques: Research Round 2

**Date:** 2026-12-22
**Status:** Research catalogue. The **zero-cost implementation of each item is defined in §0.1** and takes precedence over the original design notes.
**Goal:** Identify techniques beyond the core design ([03](03-architecture.md), [06](06-search-ranking.md)) that raise RPDE from "strong search engine" to "research-grade discovery platform". Each item states the evidence, how it fits Cloudflare, cost/effort, and how we would measure it. A final section lists techniques we **evaluated and rejected**, with reasons. A justified rejection is as much a design contribution as an adoption.

## 0. Summary: what to adopt

| # | Technique | Value | Effort | Tier |
|---|---|---|---|---|
| T1 | Full-text passage retrieval (GROBID on Containers) | Very high | High | **1** |
| T2 | Grounded answers with verified citations ("Ask" mode) | Very high | Med | **1** |
| T3 | Citation context + intent ("how is this paper cited?") | High | Med | **1** |
| T4 | Research-integrity signals (retractions) | High | Low | **1** |
| T5 | Global-IDF BM25 rescoring + `fts5vocab` statistics | High (DB depth) | Low | **1** |
| T6 | UMBRELA-style LLM relevance judgements (qrels) | High (eval rigour) | Low | **1** |
| T7 | Analytics lakehouse (Pipelines → Iceberg on R2 → SQL) | High (DB depth) | Med | **1** |
| T8 | Unbiased LTR from clicks + interleaving | High | Med | 2 |
| T9 | Scientific knowledge graph (Task/Method/Dataset/Metric) | Very high | High | 2 |
| T10 | Citation-contrastive fine-tuned paper embeddings (SciNCL) | Med–High | Med | 2 |
| T11 | Listwise LLM reranking (RankGPT / FIRST) in Deep mode | Med | Low | 2 |
| T12 | Emerging-trend detection (BERTrend-style dynamic topics) | High (demo value) | Med | 2 |
| T13 | Expert finding + reading-path generation | Med–High | Low | 2 |
| T14 | Matryoshka dimension truncation (vector cost) | Med | Low | 2 |
| T15 | Query performance prediction → adaptive cascade | Med | Low | 2 |
| T16 | Spelling correction / "did you mean" from `fts5vocab` | Med | Low | 2 |
| T17 | Contradiction detection + novelty check | High (wow) | Med | 3 |
| T18 | Semantic query cache | Low–Med | Low | 3 |
| T19 | Managed Cloudflare AI Search as a baseline | Med (eval) | Low | 3 |

**This table is the original assessment.** §0.1 says what was built, what is planned and what was dropped.

## 0.1 Zero-cost adaptation (normative, overrides the per-item "Design" notes below)
The research below was written before the $0 decision (ADR-014). Each technique is implemented as follows in the current architecture ([03](03-architecture.md)):

| # | Zero-cost implementation | Roadmap |
|---|---|---|
| T1 Full-text passages | GROBID runs **offline** (Docker on GitHub Actions or a laptop) for a **~10–20k OA paper subset**. Passages go into an extra static segment (`/idx/vN/pas/…`, same formats as the doc store, lexical and IVF index) **only if the file budget allows**. Otherwise defer. | Phase 5+, optional |
| T2 Ask mode | An answer from the graded abstracts, each sentence checked against what it cites ([16](16-deep-search.md) §7). | Phase 5 |
| T3 Citation intent | Offline (S2 contexts or a classifier on the local GPU). Intent counts stored as columns and contexts in graph blocks (format v2). | Optional |
| T4 Retractions | The Retraction Watch list is applied at every index build ([05](05-data-pipeline.md)); search hides retracted papers and their pages say so | **Built** |
| T5 Global IDF | **Built in.** A single static index has global statistics by construction. `fts5vocab` is unnecessary. | Done by design |
| T6 UMBRELA judging | Qwen3-8B on the **local GPU** (0 neurons), checked against public expert grades (ADR-035) | **Built** |
| T7 Lakehouse | The corpus itself is Parquet queried with DuckDB. Usage analytics are dropped: the site records no clicks | Partly |
| T8 ULTR + interleaving | Dropped: needs far more traffic than a course project gets | — |
| T9 Knowledge graph | Offline extraction (fine-tuned SciERC/SciER model on the local GPU). Entities as static `ent/` blocks + an entity column. | Optional |
| T10 SciNCL fine-tune | Local GPU (SciBERT-size, fits 8 GB). Only affects `similar` (ADR-013). | Optional |
| T11 Listwise LLM rerank | Deep Search only: papers are graded one by one instead ([16](16-deep-search.md)) | Phase 5 |
| T12 Emerging trends | Offline monthly clustering of the stored vectors → static topic blocks | Optional |
| T13 Experts + reading paths | Author vectors offline → static. Reading paths computed in the browser over CSR (**built**). Experts not started. | Phase 5 |
| T14 Dimension reduction | **Measured and rejected for bge-m3:** PCA to 128-d kept 67% of the variance and lost recall; the index uses 1024-bit sign codes scored against the float query instead ([04](04-storage-and-index-format.md) §8.1, ADR-027). Revisit: Qwen3-Embedding (ADR-030) is Matryoshka-trained (output dimensions 32–1024), so a shorter probe vector may now hold up | Done (measured) |
| T15 QPP adaptive rerank | **Tested and dropped** ([06](06-search-ranking.md) §7, ADR-039): the rule skipped no query and its signals did not predict the gain. | Phase 3 |
| T16 Spelling | Vocabulary + df collected by the index builder (format v2 has no dictionary file). The SymSpell index is built at compaction as a static file read by the browser. | Optional |
| T17 Contradiction / novelty | Deep Search extension | Stretch |
| T18 Semantic query cache | Dropped (exact repeats are cached; near-repeats risk wrong results) | — |
| T19 AI Search baseline | Only if it is available on Free within limits on a small subset. Otherwise skip. | Optional |

---

## Tier 1

### T1. Full-text passage retrieval for open-access papers
**Why:** Abstracts hide most of a paper's content (methods, datasets, results). OpenScholar answers questions from **~250M passage embeddings over 45M open-access papers**, and passage-level evidence is what makes grounded answers (T2) possible.
**Evidence:** On PDF parsers, GROBID has the best overall F1 in a multi-tool benchmark, is the only tool good at section extraction (F1 0.74), and processes about 120 pages/s on one commodity server (~400× faster than Nougat). Nougat is better on math but needs a GPU.
**Design:**
- Scope: OA papers with arXiv source/PDF and permissive licences (start with cs.* arXiv, about 300–500k papers).
- **GROBID runs in Cloudflare Containers** (custom instance up to 4 vCPU / 12 GiB). A Queue consumer feeds PDFs from R2 to the container and writes TEI-XML → sections → passages.
- Chunking: section-aware, ~200–300 tokens, 15% overlap. Keep `section_type` (intro/method/results/related-work) from GROBID headings.
- New store: `cat_NN.passages(paper_id, ord, section, text)` + FTS5 `passages_fts` + a Vectorize index `passages-q1024` (≈ 30 passages × 300k ≈ 9M vectors, close to the cap, so check the 10M/20M limit or split across two indexes).
- Retrieval: a third candidate list in RRF ("passage hits", aggregated to the paper by **max-passage** plus a top-3 sum), and passage snippets as "evidence" in results.
**Measure:** Recall@20 on LitSearch questions whose answers lie beyond the abstract. Ablation row "+ passages".

### T2. "Ask" mode: grounded synthesis with verified citations
**Why:** This is the defining 2025–2026 capability (OpenScholar, PaperQA2, Ai2 ScholarQA). In expert pairwise comparisons OpenScholar's answers were preferred about 70% of the time, and PaperQA2 matched or beat domain experts on retrieval and cited summarisation.
**Design (on the Deep Search Workflow):**
1. Retrieve passages (T1) + abstracts → rerank → top-15 evidence chunks.
2. The LLM drafts an answer where **every sentence carries `[n]` citations** to evidence IDs.
3. **Self-feedback loop** (OpenScholar-style): the LLM critiques the draft for unsupported claims and missing aspects, then issues follow-up retrievals (≤ 2 rounds).
4. **Citation verification:** for each (sentence, cited passage) pair, an entailment check (LLM JSON: supported / partial / unsupported). Unsupported sentences are removed or rewritten. We report the **citation precision/recall**.
5. The output is stored with its evidence, so a user can click from a claim to the passage.
**Measure:** a sample of ScholarQABench-style questions (CS subset) with human preference judgements, the citation-support rate, and the hallucinated-reference rate (must be 0: references can only point to retrieved IDs, which is enforced by the schema).

### T3. Citation context and intent
**Why:** "Cited 5,000 times" says nothing about *how* a paper is cited. SciCite classifies intents (background / method / result comparison), and Semantic Scholar marks "highly influential" citations. Current classifiers reach about 89–90 Macro-F1 on SciCite.
**Design:**
- Source A: the S2 `citations` dataset (contexts + intents + influential flag) for papers in our corpus, subject to the licence check.
- Source B (own): extract citation sentences from GROBID TEI (T1), then classify intent with a small fine-tuned model offline, or with an LLM (validate on SciCite test).
- Schema: extend `cites_in` with `intent`, `is_influential`, plus a new `citation_contexts(dst, src, ord, sentence)`.
- Features: `n_method_citations`, `influential_cite_ratio` → LTR. UI: a "How it's cited" tab with grouped snippets, and a filter "papers that *use* this method".
- **Bonus:** citation contexts are excellent **query–document training pairs** for the LTR and the CitCtx benchmark ([08](08-evaluation-plan.md)).

### T4. Research-integrity signals
**Why:** A professional engine must not silently rank retracted work highly.
**Data:** Retraction Watch data is open via Crossref: a REST filter `update-type:retraction` plus a **daily-updated CSV** at `gitlab.com/crossref/retraction-watch-data` (~50k+ retractions). It needs citation as a source.
**Design:** the daily Cron pulls the CSV diff, maps DOIs via `alias_router`, and sets `papers.integrity_status ∈ {ok, retracted, expression_of_concern, corrected}`. Effects: a visible badge, a strong LTR demotion (or exclusion by default), and a "cites retracted work" warning computed by a reverse lookup over `cites_in`.
**Effort:** about 1 day. High credibility value.

### T5. Global-IDF BM25 rescoring (a distributed-IR fix with database depth)
**Problem (from [06](06-search-ranking.md) §3.1):** each shard's FTS5 `bm25()` uses **local** document frequencies.
**Technique:**
- SQLite's `fts5vocab` virtual table exposes per-term document counts: `CREATE VIRTUAL TABLE papers_vocab USING fts5vocab(papers_fts, 'row');`
- A nightly job aggregates `SELECT term, doc FROM papers_vocab` from all shards into `global.term_df(term, df)` + `N`, and keeps the top-K terms in KV (rare-term DF is computed on demand).
- Online: candidates still come from per-shard FTS (for recall), but the **top-200 are rescored in the Worker with global-IDF BM25** over title + abstract tokens (text is already fetched for features). This gives `bm25_global` as an LTR feature.
**Measure:** ablation row A (single DB) vs B (sharded local IDF) vs B+T5. A good result is "T5 closes the gap".
**Also enables** T16 (spelling) and query-term-specificity features (max IDF of query, used in T15).

### T6. UMBRELA-style LLM relevance judgements
**Why:** Our evaluation uses LLM-judged pools. UMBRELA (an open reproduction of Bing's LLM assessor) produced run rankings that **correlate highly with fully manual NIST judgements in TREC 2024 RAG (77 runs, 19 teams)**. Counterpoint (arXiv 2412.17156): LLMs can't fully replace humans, and they are *more lenient*.
**Design:** use the UMBRELA prompt protocol (0–3 grading with intermediate reasoning steps), with two different open-weight LLMs on Workers AI, and report inter-LLM agreement plus **human audit κ on 300 pairs**. Use LLM qrels for **system comparisons only** (run ranking), never as the sole evidence for absolute scores. This calibrated approach is what reviewers expect.

### T7. Analytics lakehouse: separate OLTP from OLAP
**Why:** This is a core advanced-database concept. D1 is our OLTP/serving store, and logs and analytical history belong in a columnar lakehouse.
**Platform:** Cloudflare's data platform: **Pipelines** (ingest events, SQL transforms, **exactly-once** writes to Iceberg), **R2 Data Catalog** (managed **Apache Iceberg** REST catalog), and **R2 SQL** (serverless distributed queries, now with JOINs). These were renamed in Oct 2026 to Basin Pipelines / Basin Catalog / Basin SQL, and the old names keep working. External engines (DuckDB, Spark) can read the same tables.
**Design:**
- `search_events`, `click_events` and `deep_runs` stream from the Worker → Pipeline → Iceberg tables partitioned by `day`.
- The **corpus snapshot history** is also kept as Iceberg tables (`works_snapshot`), using **time travel** for "what did the corpus look like at snapshot X" and schema evolution across OpenAlex changes.
- Offline jobs (LTR training data, trend detection T12, click models T8) read Iceberg with DuckDB. The admin dashboard queries R2 SQL.
**Course value:** a Lambda/lakehouse architecture discussion (row vs columnar, partitioning, snapshot isolation, exactly-once ingestion).

---

## Tier 2

### T8. Unbiased learning-to-rank from clicks + interleaving
- Clicks are position-biased. ULTR (Oosterhuis & de Rijke tutorial) uses **inverse propensity scoring**, which reweights clicks by the estimated probability that the position was examined. The **Dual Learning Algorithm** learns propensities and the ranker jointly.
- Propensity estimation: **randomised swap intervention** on 2% of traffic (swap results at positions k and k+1), as in the eCommerce position-bias study. This gives clean examination estimates.
- Online comparison: **team-draft interleaving** for ranker A/B with low traffic. Note the reported bias of interleaving under position/selection bias, so validate with counterfactual (LogOpt-style) estimates.
- Feeds the LightGBM training as an extra labelled source with IPS weights.

### T9. Scientific knowledge graph (Task / Method / Dataset / Metric)
**Why:** This enables queries like "methods evaluated on ImageNet for few-shot classification", leaderboard-like views and entity pages. It is the biggest *discovery* upgrade beyond plain search.
**Evidence:** SciERC defines entity types Task, Method, Metric, Material and relations (Used-for, Compare, Part-of...). SciER adds full-text datasets/methods/tasks with TRAINED-WITH / EVALUATED-WITH. **Caution:** on GSAP-ERE, LLM prompting reached only **NER 44.4% / RE 10.1%** vs fine-tuned **80.6% / 54.0%**. Do not trust zero-shot LLM relation extraction.
**Design:**
- Extraction: entities first, using a fine-tuned small model (SciERC/SciER-trained) offline, with an LLM only for canonicalisation. Relations are restricted to high-precision patterns (`method EVALUATED-WITH dataset` from results sections and tables via T1).
- **Entity linking/canonicalisation:** embed the mention + context, cluster (HDBSCAN), and use an LLM to name each cluster (e.g. "BERT", "BERT-base", "Devlin et al. model" → one entity).
- Schema (`global`): `entities(id, type, name, description)`, `entity_aliases`, `paper_entities(paper_id, entity_id, role, confidence)`, `entity_relations(src, rel, dst, paper_id, confidence)`.
- Search: entity facets + "entity-aware" query parsing (detect dataset/method names via `suggest_fts`).
**Measure:** entity F1 on the SciERC test set, plus precision of a 200-triple human audit.

### T10. Citation-contrastive fine-tuned paper embeddings
- **SciNCL** samples positives and hard negatives from **k-nearest neighbours in a citation-graph embedding** with a margin that avoids collisions, and it beats SPECTER on SciDocs (11/12 metrics without leakage).
- **Constraint:** the query-side embedder must run on Workers AI (ADR-004), so we **only fine-tune the paper→paper index** (`papers-sim768`), which needs no query-time encoding. That makes it a clean fit.
- Graph embedding (node2vec/ProNE on our citation graph) → SciNCL sampling → fine-tune SPECTER2-base offline → re-embed → compare with stock SPECTER2 on our similarity benchmark.

### T11. Listwise LLM reranking for Deep/Ask modes
- RankGPT-style listwise permutation with a **sliding window (size 20, stride 10)**. RankZephyr shows open 7B models match GPT-4 here, and **FIRST** reads the ranking from the first token's logits (~21–50% lower latency).
- LitSearch reported **+4.4%** from LLM reranking over the best dense retriever.
- Use only in Deep/Ask (latency). Ablation row "J + listwise".

### T12. Emerging-trend detection beyond fixed taxonomies
- OpenAlex topics are fixed, so new areas (e.g. a method named last quarter) are invisible.
- **BERTrend**: online BERTopic per time batch, merged across batches by similarity, with topics classified as **noise / weak signal / strong signal** by popularity dynamics.
- Monthly offline job: embeddings (already stored) → UMAP → HDBSCAN per month → c-TF-IDF labels + LLM names → merge with previous months → growth metrics → `global.emerging_clusters`. The "Emerging" dashboard shows weak signals with their seed papers.
- Caveat from the literature: classic dynamic LDA sometimes wins on coherence, so report both.

### T13. Expert finding + reading paths (cheap, high-value graph features)
- **Experts:** author vector = citation-weighted mean of their papers' embeddings (a separate Vectorize namespace). "Find experts on X" = ANN over author vectors + h-index prior. This is the classic expert-retrieval problem (TREC Enterprise).
- **Reading path:** for a topic or Deep Search result set, build the induced citation subgraph, then do a **topological sort weighted by PageRank** so foundations come first: "read these 10 in this order". Recursive CTE / Worker BFS showcase.

### T14. Matryoshka dimension truncation
- Matryoshka-trained embedders keep most quality when truncated. The Qwen3-VL report cites **1024→512 costing ~1.4%** retrieval quality for 50% storage. Binary quantization *without* rescoring hurts badly, and *with* rescoring recovers most of the loss (Azure: about 97% quality).
- Vectorize stores float32 at a fixed dimension, so the practical lever is **index dimension**: evaluate 1024 vs 512 vs 256 (if the chosen model is MRL-trained) for cost vs nDCG. Report the cost/quality Pareto curve. Binary + rescoring would need a custom index, so it is out of scope.

### T15. Query performance prediction (QPP) → adaptive cascade
- Pre-retrieval predictors (max/avg IDF of query terms from T5, query length, term specificity) and post-retrieval ones (BM25 vs dense list overlap, score gap at rank 1–10, Clarity) predict a query's difficulty.
- Use them to **decide adaptively**: skip the cross-encoder when lists agree strongly (easy query), and suggest Deep Search when predicted difficulty is high. This saves cost and latency, and is measured by "quality at fixed cost".

### T16. Spelling correction and query suggestions
- Vocabulary + DF from `fts5vocab` (T5) → a SymSpell-style dictionary in KV. Correct only out-of-vocabulary terms, and prefer high-DF candidates. Acronym-aware: never "correct" tokens found in the vocabulary.
- "Did you mean", plus related queries from co-click data (T7).

---

## Tier 3 (stretch)
- **T17. Contradiction and novelty.** PaperQA2's ContraCrow found about 2.3 contradictions per biology paper, with 70% validated by experts. Offer a "papers that disagree" panel on Ask answers (claim extraction → retrieve counter-evidence → LLM grading on a Likert scale). **Novelty check:** paste your abstract → nearest prior work + an LLM assessment that cites evidence (NoveltyScope-style).
- **T18. Semantic query cache:** a small Vectorize index of past query embeddings. If cosine ≥ 0.97 with the same filters, reuse the ranked list. Risky for subtle query differences, so it needs an eval of its false-hit rate.
- **T19. Managed baseline:** Cloudflare **AI Search** now offers hybrid BM25 + vector with RRF and an optional cross-encoder, and became GA in Oct 2026. It is capped at **500k files with keyword search**, so it can't hold our corpus. It is ideal as a **baseline on a 500k subset** that shows what our custom engine adds (LTR, graph, sharding).

---

## Rejected (with reasons)
| Technique | Why not (for now) |
|---|---|
| **ColBERTv2 / PLAID late interaction** | Even with residual compression (6–10× smaller), multi-vector storage stays an order of magnitude above single-vector. There is no native multi-vector support in Vectorize, and PLAID's speedups need a custom engine. Revisit only with a containerised index. |
| **SPLADE learned sparse** | Small BEIR gain on scientific sets (SCIDOCS 0.158 → 0.159). It needs a custom inverted index that FTS5 can't host. |
| **Zero-shot LLM relation extraction for the KG** | GSAP-ERE: RE F1 10.1% (prompting) vs 54.0% (fine-tuned). Use fine-tuned extractors instead. |
| **Binary-quantised vectors** | Not supported by Vectorize. Without rescoring, quality drops significantly. |
| **In-house author disambiguation (S2AND)** | OpenAlex IDs are adequate for v1. S2AND is documented as the reference method. |

---

## Professional-engineering upgrades (non-ML)
| Area | Upgrade |
|---|---|
| API | Generate an **OpenAPI 3.1** spec from Zod schemas, a typed client SDK, and versioned deprecation headers |
| Testing | **Property-based tests / fuzzing** of the query parser (FTS5 injection, pathological queries), DO/Workflow tests in `vitest-pool-workers`, golden-file tests for ranking |
| Resilience | **Chaos tests:** inject a shard timeout, AI failure or Vectorize error in staging and assert degraded-mode behaviour + SLOs |
| Data | **Data contracts** for OpenAlex fields (schema checks before load), **lineage** (every row carries `snapshot` + `ingest_run_id`) |
| Ops | SLO dashboard (error budget), on-call style runbooks, cost dashboard per stage |
| Compliance | A sources and attribution page (OpenAlex CC0, S2 attribution, arXiv licences, Retraction Watch citation), GDPR-style user data export/delete, privacy policy for logs |
| UX | Accessibility audit (WCAG 2.2 AA), keyboard-first search, shareable result URLs, BibTeX/Zotero export |
| Docs | Architecture diagrams kept as code (Mermaid), ADRs for every major change, and a reproducible `make eval` |

---

## Sources
- OpenScholar: [arXiv 2411.14199](https://arxiv.org/abs/2411.14199), [Ai2 blog](https://allenai.org/blog/openscholar)
- PaperQA2: [arXiv 2409.13740](https://arxiv.org/abs/2409.13740), [FutureHouse](https://www.futurehouse.org/paperqa)
- PDF parsing: [Benchmark of PDF extraction tools (arXiv 2303.09957)](https://arxiv.org/abs/2303.09957), [Nougat (arXiv 2308.13418)](https://arxiv.org/pdf/2308.13418), [GROBID vs Nougat speed (arXiv 2410.09871)](https://arxiv.org/html/2410.09871v2), [CUHK PDF tools comparison 2026](https://scrp.econ.cuhk.edu.hk/blog/analysis/2026/07/31/pdf-processing)
- Citation intent: [SciCite (arXiv 1904.01608)](https://arxiv.org/abs/1904.01608v2), [S2 Open Data Platform (arXiv 2301.10140)](https://arxiv.org/pdf/2301.10140), [LLMs for citation intent (arXiv 2502.14561)](https://arxiv.org/pdf/2502.14561)
- Retractions: [Crossref Retraction Watch docs](https://crossref.org/documentation/retrieve-metadata/retraction-watch/), [Crossref blog](https://www.crossref.org/blog/retraction-watch-retractions-now-in-the-crossref-api/)
- LLM judges: [UMBRELA (arXiv 2406.06519)](https://arxiv.org/html/2406.06519v1), [TREC 2024 RAG assessment study (arXiv 2411.08275)](https://arxiv.org/html/2411.08275v1), [Critique (arXiv 2412.17156)](https://arxiv.org/pdf/2412.17156), [UMBRELA on other LLMs (arXiv 2507.09483)](https://arxiv.org/html/2507.09483v1)
- Lakehouse: [Cloudflare Data Platform blog](https://blog.cloudflare.com/cloudflare-data-platform), [Basin SQL changelog](https://developers.cloudflare.com/changelog/product/basin-sql/), [R2 Data Catalog dashboard](https://developers.cloudflare.com/changelog/post/2026-05-28-r2-data-catalog-dashboard/)
- ULTR: [ULTR tutorial (arXiv 1907.07260)](https://ar5iv.labs.arxiv.org/html/1907.07260), [Dual Learning Algorithm (arXiv 1804.05938)](https://arxiv.org/pdf/1804.05938v2.pdf), [Position bias estimation (arXiv 1812.09338)](https://arxiv.org/pdf/1812.09338), [LogOpt (arXiv 2007.12719)](https://ar5iv.arxiv.org/html/2007.12719)
- Scientific KG: [SciERC (arXiv 1808.09602)](https://arxiv.org/pdf/1808.09602), [SciER (arXiv 2410.21155)](https://export.arxiv.org/pdf/2410.21155), [GSAP-ERE (arXiv 2511.09411)](https://arxiv.org/pdf/2511.09411v1)
- Embeddings: [SciNCL (EMNLP 2022)](https://aclanthology.org/2022.emnlp-main.802), [Qwen3-VL-Embedding MRL results (arXiv 2601.04720)](https://arxiv.org/pdf/2601.04720), [Nemotron 3.5 Embed (arXiv 2612.02850)](https://arxiv.org/pdf/2612.02850), [Azure compression evaluation](https://techcommunity.microsoft.com/blog/azure-ai-services-blog/-/4404866)
- LLM reranking: [RankZephyr (arXiv 2312.02724)](https://arxiv.org/pdf/2312.02724), [FIRST (arXiv 2406.15657)](https://arxiv.org/pdf/2406.15657), [FIRST reproduction (arXiv 2411.05508)](https://arxiv.org/html/2411.05508v2)
- Trends: [BERTrend (arXiv 2411.05930)](https://arxiv.org/html/2411.05930v1), [WISDOM (arXiv 2409.15340)](https://arxiv.org/pdf/2409.15340), [Emerging science via topic modelling (Nature HSSC)](https://www.nature.com/articles/s41599-024-03044-y.pdf)
- Late interaction: [ColBERTv2 (arXiv 2112.01488)](https://arxiv.org/abs/2112.01488), [PLAID (arXiv 2205.09707)](https://arxiv.org/pdf/2205.09707)
- Cloudflare: [Containers limits](https://developers.cloudflare.com/containers/platform-details/limits), [custom instance types](https://developers.cloudflare.com/changelog/post/2026-01-05-custom-instance-types/), [AI Search hybrid search](https://developers.cloudflare.com/ai-search/configuration/indexing/hybrid-search/), [AI Search GA](https://developers.cloudflare.com/changelog/post/2026-10-01-ai-search-generally-available/)
