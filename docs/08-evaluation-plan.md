# 08 — Evaluation Plan

Two kinds of claims need evidence:
- **Retrieval quality:** does each ranking stage earn its place?
- **Storage-engine quality:** do our index structures (pruning, quantisation, IVF, compression) meet their space/time/accuracy trade-offs inside the free-tier budgets?

## 1. Research questions
| RQ | Question |
|---|---|
| RQ1 | How much does hybrid retrieval (BM25F + dense, RRF) improve over each alone on scientific literature search? |
| RQ2 | Does GBDT LTR with graph/impact features beat RRF, and which feature groups matter? |
| RQ3 | Does the cross-encoder add quality worth its neurons? Does adaptive (QPP) reranking keep most of the gain at a fraction of the cost? |
| RQ4 | What do **impact quantisation** and **static index pruning** cost in quality, and what do they save in space and CPU? |
| RQ5 | What recall does **IVF with sign codes and asymmetric scoring** achieve vs exact search, as a function of `nprobe`, cluster size and CPU, on paper queries and on real text queries? |
| RQ6 | Do citation expansion and Deep Search improve recall on complex questions? With what judge reliability? |
| RQ7 | Can the full system meet its latency SLOs within Workers Free limits (10 ms CPU, 100k requests, 10k neurons)? |

## 2. Test collections
| Set | Construction | Size | Use |
|---|---|---|---|
| **LitSearch** (EMNLP 2024) | Expert-checked literature-search questions with gold papers (ML/NLP) | 597 | **Primary external benchmark, test only.** Map gold IDs → our keys and report coverage. Missing gold papers are added to the corpus, disclosed. |
| **CitCtx-RPDE** | Citation sentence → cited paper. Split by citing paper. | 2k test / 50k train | Tried as ranker training data and rejected: it teaches popularity, not relevance (ADR-034) |
| **Judged pool** | Pooled top-30 from all systems for 200 queries (70 keyword, 70 NL, 30 navigational, 30 author) | ~6k pairs | Graded nDCG; two judges, for the agreement statistics |
| **Judged generated queries** | 964 queries written from 1,250 source papers across five popularity levels, top results graded 0–3 by Qwen3-8B ([15](15-ranker-training-research.md)) | 36k pairs; 688 / 129 / 112 train / dev / test queries | Ranker training and ship gates (ADR-035) |
| **Expert-graded pairs** | CSFCube (computer science) and TREC-COVID (biomedicine) | 984 pairs | How far the AI judges agree with human experts |
| **Behaviour cases** | Exact titles; surname + two topic words | 200 + 200 | Ship gate for every index and ranker |
| **Navigational set** | DOI / arXiv / title-paste queries with a known target | 300 | MRR, success@1 |
| **Similarity set** | Held-out citation prediction pairs | 5k | `similar` blend (MAP, nDCG) |
| **ANN dev queries** | 1,000 queries with exact float top-100 ground truth | 1k | Recall@k for IVF configurations |

**Relevance judgements:** UMBRELA protocol (0–3) with open-weight LLMs on the **local GPU** (no Workers AI neurons). Two were compared with human expert grades: Qwen3-8B reached κ 0.53 on CSFCube, where two experts reach 0.47 with each other; Llama 3.1 8B reached 0.31 and graded too high. **Qwen3-8B is therefore the only judge of the training data** (ADR-035). Nobody on the project labels by hand. LLM judgements are used for *system comparison*, not as sole evidence for absolute scores.

**Leakage rules:** the ranker trains on the judged generated queries, split by query; none of their source papers is an answer in a test set. LitSearch is never used for training or tuning. Hyper-parameters are tuned on dev splits only.

## 3. Metrics
| Aspect | Metrics |
|---|---|
| Ranking | nDCG@10, Recall@20, Recall@100 (first stage), MRR / success@1 (navigational), MAP |
| Significance | Paired randomisation test (10k permutations) between adjacent rows. 95% bootstrap CIs. Holm correction across the table. |
| Index | Bytes per structure, bits/posting, compression ratio vs raw, build time, file count |
| ANN | Recall@10/100 vs exact, vectors scanned, CPU µs/query |
| Serving | Server-Timing p50/p95/p99 per stage, `cpuTime` p50/p99 per endpoint (`/v1/search/embed`, `/v1/search/rank`, `GET /v1/search`; production logs), work units, subrequests/search |
| Browser (ADR-031) | time to first results and to final results in a fresh and a warm browser (Playwright, 4G throttling), bytes downloaded per search, longest main-thread task on a 4× slowed CPU |
| Budget | Neurons/search by bucket, requests/day headroom, D1 rows written/day |
| Deep/Ask | Recall@50 vs standard, judge precision vs human, citation-support rate, unsupported-sentence rate, neurons/run |

## 4. Retrieval ablation table
| # | System | LitSearch R@20 | LitSearch nDCG@10 | CitCtx nDCG@10 | Pool nDCG@10 | CPU p99 | Neurons/q |
|---|---|---|---|---|---|---|---|
| A | BM25F exact (float impacts, no pruning; offline reference) | | | | | — | 0 |
| A1 | BM25F u8 impacts | | | | | | 0 |
| A2 | A1 + static pruning (df > 20k → top 20k) | | | | | | 0 |
| A3 | A2 + score-at-a-time early termination over 8 KB heads + ≤ 2 tails (production lexical) | | | | | | 0 |
| B | Dense exact float (offline reference) | | | | | — | |
| B1 | Dense IVF, 8–12 probes + 1-bit asymmetric scoring (production dense, ADR-027) | | | | | | |
| B2 | First IVF layout: PCA-128 probing + Hamming + int8-128 (rejected; doc 04 §8.1) | | | | | | |
| C | RRF(A3, B1) | | | | | | |
| D | C + LTR (text features) | | | | | | |
| E | C + LTR (+ graph/impact features) | | | | | | |
| F | E + citation expansion, placed after the first 20 (Deep path only) | | | | | | |
| G | E + cross-encoder always (title + 1,200 chars) | | | | | | |
| G1 | E + cross-encoder always (title + 300-char card snippet; production standard, ADR-039) | | | | | | |
| H | E + cross-encoder with skip rule v1 (rejected: it never skips, ADR-039) | | | | | | |
| I | Deep Search, one round ([16](16-deep-search.md) §6) | | | | | | |
| J | Deep Search, two rounds | | | | | | |
| K | I + listwise LLM rerank | | | | | | |

**Measured:** rows A–H on the sample index are in [results/litsearch-sample.md](results/litsearch-sample.md) (`uv run rpde eval litsearch`; `--profile full` runs the production rows on the full corpus, without the in-memory references A, A1, A2 and T0–T3), with the tokenizer ablation and paired tests. A→A3 answers RQ4 (cost of our lexical engineering choices). B→B1 answers RQ5. G vs G1 measures what the shorter rerank text (ADR-025) costs in quality; G1 vs H tested the skip rule (RQ3): it skipped no query, so the two rows are equal (ADR-039). Feature-group importance (gain + drop-group retraining) answers RQ2.

## 5. Embedder bake-off (Phase 1)
Candidates available both on Workers AI and as open weights: `bge-m3`, `qwen3-embedding-0.6b`, `embeddinggemma-300m`. Protocol: a 100k-paper sub-corpus containing all LitSearch gold papers, dense exact retrieval. Report R@20 / nDCG@10, neurons per 1k queries, dimension (index size), and local-GPU embedding throughput. **Selection: quality first, then index size, then neurons.** The decision is recorded as ADR-009 / ADR-030: Qwen3-Embedding-0.6B, R@20 0.692 vs 0.613 for bge-m3 (p_Holm 0.0002) at the same index size ([results](results/embedder-bakeoff.md)). Because the bake-off ran on the LitSearch queries, LitSearch numbers after the switch are not strictly held out; the report says so.

## 6. Storage-engine experiments
| Experiment | Variables | Output |
|---|---|---|
| Postings compression | varint vs BP128, segment sizes | bits/posting, decode ns/posting (Node + workerd) |
| Impact quantisation | 6/8/10-bit | nDCG delta vs float, size |
| Static pruning | prune df threshold {5k, 20k, 50k, ∞}, keep {5k, 20k} | nDCG vs size vs work units |
| Early termination | work-unit budget {50k … 400k} | nDCG vs CPU curve |
| IVF | docs per cluster {244, 488, 976}, nprobe {8 … 32}, probe space {PCA-128, PCA-256, full}, code {1-bit, 2-bit} | 10@100, 100@100 and LitSearch gold R@20 vs CPU vs bytes (Pareto plot; first results in doc 04 §8.1) |
| Doc-ID ordering | random vs topic-clustered | postings size, block fetches per query |
| Block size | 256/512/1024 docs | fetch count vs bytes per paper page |
| Read path (ADR-025) | pack size {32, 64, 96 KB}, head cap {4, 8, 16 KB}, nprobe {6, 8, 10} | Worker reads, bytes and Cloudflare `cpuTime` per search vs nDCG@10 (re-runs the spike 02 harness on the real index) |
| Hot-set load | the whole feature file, prefetched by the embed request (ADR-049) | cold-isolate `cpuTime` of embed and rank, failed requests |

## 7. Serving and load tests
- **Local:** `tools/bench` runs the search handler in workerd (`wrangler dev`) over 1,000 replayed queries and records work units and CPU time.
- **Production (gentle):** k6 at ≤ 5 RPS for 10 minutes (~3k requests, 3% of the daily cap) from 2 regions. Cold vs warm isolates. Report latency CDFs per stage, `cpuTime` from logs and subrequest counts.
- **Budget simulation:** replay a synthetic day (40k searches, 20 deep runs, 1.5k new papers) against the BudgetDO logic in tests, and assert that no bucket overruns and the degradation order is correct.

## 8. Online metrics (not planned)
The site records no clicks. A course project has too little traffic for click data to say anything, and not collecting it keeps visitors' searches private. The methods are described in [12](12-advanced-techniques.md) T8.

## 9. Continuous evaluation
| Gate | When | Blocks merge/deploy if |
|---|---|---|
| Fast eval (planned; today the author runs the evaluation locally) | every PR touching `packages/ranking`, `tokenizer`, `index-format`, `query-parser` | nDCG@10 drops > 1.0 pt or work units rise > 15% |
| Quality gate (`rpde weekly`) | weekly compaction | nDCG@10 drops > 1.5 pts vs production, or ANN 10@100 < 0.80 |
| Canary (20 queries, production) | daily GitHub Action | more than one known paper missing from its expected positions, a failed search, vector search off, median > 6 s, or no new papers collected for 36 h |

Results are stored in [`docs/results/`](results/) as JSON and Markdown.
