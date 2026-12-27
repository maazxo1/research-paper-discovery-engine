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
Run on 2026-12-27 with `pnpm --filter @rpde/eval-runner storage <name>` (`tools/eval-runner/src/storage.ts`); one file each in `docs/results/storage-*.json`. Quality is LitSearch, 597 questions. Differences are in nDCG@10 against the first or served row, with a 95% paired bootstrap interval. Experiments that need another index use the 98,821-paper sample ("sample"); those that only read the served index in another way use all 1,044,636 papers ("full"). LitSearch is test data (§2), so these rows explain the design; no setting was changed because of them.

| Experiment | Finding | Served setting |
|---|---|---|
| Postings compression (`postings-compression.json`) | BP128 saves almost nothing over varints, because impact order cuts lists into short segments | BP128 |
| Impact precision | 6 bits rank as well as floating point and save 19% of posting bytes | 8 bits |
| Static pruning | Keeping 20,000 postings of common words costs nothing measurable and scores 26% fewer postings; keeping 1,000 clearly hurts | 20,000 |
| Early stop | Quality falls below 100,000 postings a search. The capped heads and two tails never reach 100,000, so the browser's limit of 200,000 is only a safety net | 200,000 |
| Paper order | Topic order hardly shrinks postings (1%), but a result page opens 3 times fewer card files | topic |
| Block size | 256 papers would halve a paper page's download, but bring the index to about 22,000 files, over the limit of 20,000 | 512 |
| Pack size | 32 KB packs give identical results for half the download, but about 30,700 files at 1M papers, also over the limit | 96 KB |
| Head size | 4 KB scores 43% fewer postings without a measurable nDCG loss, but R@20 falls by 0.03; 16 KB gains nothing measurable | 8 KB |
| Clusters opened | Quality rises steeply up to 16 and slowly after (32 adds 0.009 for half as much again to download); the distance rule matches a fixed 16 with slightly fewer bytes | up to 24 by distance (ADR-048) |

**What limits this design is the number of files, not bytes.** Workers Free allows 20,000 files a version, and the index has 15,849. Smaller packs and blocks would both make pages lighter. 64 KB packs would just fit (about 18,700 files) and leave no room to grow. Merging small files into larger ones read by byte range may be a way out. It is future work, and whether static assets serve byte ranges reliably is not tested.

**Impact precision** (sample, every posting scored; floating point: nDCG@10 0.358, R@20 0.565)

| Bits | R@20 | nDCG@10 | Difference | Postings | Bits per posting |
|---|---|---|---|---|---|
| 6 | 0.569 | 0.357 | -0.0009 (-0.0045 to +0.0026) | 22.2 MB | 15.18 |
| 8 | 0.569 | 0.356 | -0.0021 (-0.0052 to +0.0006) | 27.5 MB | 18.86 |
| 10 | 0.565 | 0.358 | +0.0001 (+0.0000 to +0.0002) | 34.8 MB | 23.84 |

**Static pruning** (sample): terms in more than *threshold* papers keep their *keep* best postings

| Threshold | Keep | R@20 | nDCG@10 | Difference | Postings | Scored per search |
|---|---|---|---|---|---|---|
| none | all | 0.569 | 0.356 | +0.0000 (+0.0000 to +0.0000) | 27.5 MB | 143,045 |
| 50,000 | 20,000 | 0.569 | 0.357 | +0.0008 (-0.0011 to +0.0027) | 27.5 MB | 140,824 |
| 20,000 | 20,000 | 0.560 | 0.358 | +0.0019 (-0.0042 to +0.0082) | 27 MB | 106,362 |
| 20,000 | 5,000 | 0.563 | 0.353 | -0.0027 (-0.0122 to +0.0072) | 26.4 MB | 72,518 |
| 5,000 | 5,000 | 0.532 | 0.343 | -0.0132 (-0.0264 to +0.0005) | 24.4 MB | 44,604 |
| 5,000 | 1,000 | 0.469 | 0.297 | -0.0587 (-0.0774 to -0.0387) | 22.2 MB | 16,738 |

**Early stop** (full, keyword search only)

| Limit | R@20 | nDCG@10 | Difference | Scored | Time p50 / p99 |
|---|---|---|---|---|---|
| 5,000 | 0.208 | 0.118 | -0.0750 (-0.0961 to -0.0552) | 5,174 | 0.4 / 2.0 ms |
| 10,000 | 0.232 | 0.131 | -0.0630 (-0.0828 to -0.0447) | 10,242 | 0.5 / 1.8 ms |
| 25,000 | 0.278 | 0.158 | -0.0359 (-0.0524 to -0.0207) | 25,548 | 0.9 / 2.6 ms |
| 50,000 | 0.303 | 0.176 | -0.0174 (-0.0301 to -0.0056) | 51,021 | 1.9 / 3.9 ms |
| 100,000 | 0.321 | 0.194 | +0.0000 (+0.0000 to +0.0000) | 75,292 | 2.8 / 5.5 ms |
| 200,000 | 0.321 | 0.194 | +0.0000 (+0.0000 to +0.0000) | 75,292 | 2.8 / 5.7 ms |
| 400,000 | 0.321 | 0.194 | +0.0000 (+0.0000 to +0.0000) | 75,292 | 2.8 / 5.4 ms |
| none | 0.321 | 0.194 | +0.0000 (+0.0000 to +0.0000) | 75,292 | 2.8 / 5.8 ms |

**Paper order** (postings: sample; result pages: full)

| Order | Bits per posting | Card files per 20 results |
|---|---|---|
| topic | 18.86 | 6.59 |
| year | 19.06 | - |
| random | 19.13 | 19.9 |

**Block size** (sizes: sample; result pages: full)

| Papers per file | Paper page | Files per result page | Result page | Files at 1M papers, 3 stores |
|---|---|---|---|---|
| 256 | 183 KB | 8 | 642 KB | 12,243 |
| 512 | 365 KB | 6.6 | 1,056 KB | 6,123 |
| 1,024 | 729 KB | 5.6 | 1,805 KB | 3,063 |

**Word-index files** (sample, keyword search only)

| Pack | Head | R@20 | nDCG@10 | Difference | Files | Read per search | Scored |
|---|---|---|---|---|---|---|---|
| 96 KB | 8 KB | 0.552 | 0.349 | +0.0000 (+0.0000 to +0.0000) | 711 | 1,001 KB | 57,682 |
| 32 KB | 8 KB | 0.552 | 0.349 | +0.0000 (+0.0000 to +0.0000) | 2,514 | 498 KB | 57,682 |
| 64 KB | 8 KB | 0.552 | 0.349 | +0.0000 (+0.0000 to +0.0000) | 1,053 | 771 KB | 57,682 |
| 96 KB | 4 KB | 0.522 | 0.349 | -0.0004 (-0.0116 to +0.0105) | 686 | 967 KB | 32,892 |
| 96 KB | 16 KB | 0.562 | 0.358 | +0.0083 (-0.0031 to +0.0188) | 729 | 1,024 KB | 92,354 |

**Clusters opened** (full, both searches fused)

| Clusters | R@20 | nDCG@10 | Difference | Reads | Read per search |
|---|---|---|---|---|---|
| by distance (served) | 0.535 | 0.321 | +0.0000 (+0.0000 to +0.0000) | 29.1 | 2,001 KB |
| 4 | 0.447 | 0.266 | -0.0550 (-0.0742 to -0.0359) | 17.9 | 1,292 KB |
| 6 | 0.472 | 0.286 | -0.0350 (-0.0508 to -0.0201) | 19.9 | 1,422 KB |
| 8 | 0.494 | 0.300 | -0.0211 (-0.0340 to -0.0101) | 21.9 | 1,552 KB |
| 10 | 0.508 | 0.305 | -0.0159 (-0.0284 to -0.0048) | 23.9 | 1,682 KB |
| 16 | 0.538 | 0.320 | -0.0005 (-0.0085 to +0.0067) | 29.9 | 2,061 KB |
| 24 | 0.545 | 0.326 | +0.0048 (-0.0009 to +0.0115) | 37.9 | 2,564 KB |
| 32 | 0.552 | 0.330 | +0.0087 (+0.0014 to +0.0168) | 45.9 | 3,062 KB |

The vector index itself (docs per cluster, code width) is in doc 04 §8.1, and recall against bytes in `ivf-recall.json`. The feature file's loading was measured live (ADR-049, ADR-054).

## 7. Serving and load tests
- **Local:** `tools/bench` runs the search handler in workerd (`wrangler dev`) over 1,000 replayed queries and records work units and CPU time.
- **Load (ADR-060):** `pnpm --filter @rpde/web load` sends 2 searches a second for 10 minutes, whatever the server does. Results in `load-local.json` and `load-live.json`: no failure in 1,200 searches each; new query vectors miss the 600 ms limit in both.
- **Outage drill:** `apps/worker/test/outage.test.ts` takes Workers AI, D1, the budget object and the rate limiter down, one at a time and together. Search and paper pages still answer.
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
