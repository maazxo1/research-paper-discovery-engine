# 10 — Roadmap, Milestones and Risks

## 1. MVP cut line
**Must ship:**
- the ~1M-paper static index (inverted + IVF + doc store + columns + CSR)
- hybrid search with RRF + LTR + adaptive rerank
- the delta segment
- paper page + graph view
- the weekly compaction pipeline
- the evaluation tables
- the budget/latency report
- a green CI pipeline meeting the standards

**Then, in order (time permitting):**
1. Retraction flags
2. Deep Search
3. Reading paths + similar papers polish
4. Libraries + feeds (GitHub login)
5. Ask mode
6. Emerging topics
7. Knowledge-graph entities

## 2. Phases
| Phase | Duration | Deliverables | Exit criteria |
|---|---|---|---|
| **0. Foundations + spikes** | 1 week | Monorepo scaffold, CI skeleton, standards tooling. **Spikes:** (1) Worker CPU for postings decode + Hamming + GBDT on synthetic data, (2) static-asset limits (total size, `ASSETS` binding reads, caching), (3) D1 FTS5 on free, (4) Workers AI neuron cost of the embedder and reranker, (5) local GPU ↔ Workers AI embedding parity, (6) OpenAlex S3 Parquet scan feasibility, (7) DO alarms + WebSocket hibernation on free | All 7 spike results logged in `docs/spikes/`. Any failed assumption gets an ADR. **✅ Done 2026-12-23** (ADR-022 to ADR-025). |
| **1. Data + formats** | 2 weeks | `@rpde/tokenizer`, `@rpde/index-format` (format v2 spec + golden tests), the Python pipeline to a 50k-paper sample (OpenAlex step A + B, local-GPU embeddings), the index builder producing hashed packs + tails, cluster files, feature store, card store and doc store, a Worker reader with the staged hot set, a paper page reading static files | Sample index builds and validates. **Spike 02 harness re-run on real files: Worker reads ≤ 22 files and ≤ 1.6 MB per search, Cloudflare `cpuTime` p99 ≤ 9 ms.** Paper page p95 ≤ 800 ms. Format fuzz tests green. |
| **2. Lexical + dense search** | 2 weeks | Score-at-a-time lexical, IVF build + query, embedder bake-off (ADR-009), RRF, `/v1/search` quick mode, search UI, eval harness + LitSearch mapping | Ablation rows A–C filled. ANN recall ≥ 0.93. **Amended by ADR-031** (spike 08 showed in-Worker retrieval cannot fit 10 ms): retrieval runs in the browser; on Cloudflare, `/v1/search/embed` and `/v1/search/rank` each have `cpuTime` p99 ≤ 9 ms with zero failures over 400 searches; LitSearch C0 unchanged; first search ≤ 1.5 s and repeat ≤ 400 ms (median, 4G, real browser); ≤ 50 ms of script per frame at 4× CPU. **Passed 2026-12-23** ([Worker](results/cloudflare-exit-check.md), [browser](results/split-search-live.md)). |
| **3. Full corpus + graph + LTR** (done 2026-12-27) | 2–3 weeks | Bootstrap ~1M corpus, local-GPU embeddings, graph metrics, CSR + similar, graph view, citation expansion (Deep only), CitCtx dataset, LTR training + TS evaluator + parity, adaptive cross-encoder, BudgetDO | Production deploy of the first full index (format v2). Rows D–H filled. Budget simulation green. **Met with two exceptions accepted by the owner:** the daily check finds 18 of 20 papers (target 19), and daily papers are not in searches (ADR-056). |
| **4. Freshness + ops** | 1–2 weeks | Daily delta cron (resumable), delta retrieval, compaction workflow end to end, canary, admin status, runbooks rehearsed (rollback drill) | One full weekly cycle completed automatically. |
| **5. Advanced features** | 2–3 weeks | Retractions, Deep Search ([16](16-deep-search.md): run by the browser), GitHub login + libraries + feeds, Ask with citation verification | Rows I–K filled. Deep p95 ≤ 60 s. |
| **6. Hardening + report** | 1–2 weeks | Load test, accessibility audit, security review, storage-engine experiments ([08](08-evaluation-plan.md) §6), final report + demo script | All NFRs measured. Report complete. |

## 3. Course-report deliverables checklist
- [ ] Architecture under constraints: free-tier budget table and how each limit shaped the design
- [ ] Index format specification + size breakdown per structure
- [ ] Inverted index: impacts, quantisation, pruning, early termination (with experiments)
- [ ] Vector index: IVF, binary codes, rescoring, recall/CPU Pareto curve
- [ ] Feature store + card store + CSR graph + client-side traversal
- [ ] LSM-style delta + compaction, consistency and rollback
- [ ] D1 schema, migrations, query plans
- [ ] Retrieval ablation table with significance tests
- [ ] Latency, CPU and budget report
- [ ] Scale-up discussion ([14](14-appendix-scale-up-variant.md))

## 4. Risk register
| Risk | L | I | Mitigation |
|---|---|---|---|
| Search path exceeds 10 ms CPU | M | H | Phase-0 spike. Work-unit governor. Escape hatches: lower nprobe, client-assisted lexical, split Worker. |
| Static-asset limits (total size, file count) stricter than expected | M | H | Phase-0 spike. Merge structures into fewer files. Shrink to ~700k papers. |
| Local GPU ↔ Workers AI embedding mismatch | M | M | Parity gate. Fall back to drip-embedding via cron. |
| Neuron costs higher than estimated | M | M | Daily budget per feature; each feature stops on its own when its budget is spent |
| OpenAlex snapshot scan too slow or heavy on free compute | L | M | Measured (spike 06): light-column scan ~15 min; full records via the API in 1 day with a free key (ADR-024). arXiv-only fallback corpus. |
| Licensing of reconstructed abstracts | L | M | Policy in [05](05-data-pipeline.md) §9. The data repository is private. |
| LLM-judge bias in eval | M | H | Judge checked against public expert grades (CSFCube, TREC-COVID). Used only for system comparison. |
| A Workers AI model is retired | M | H | The daily site check opens an issue. Search keeps working on keywords. Runbook for changing the embedder ([09](09-deployment-ops.md) §7). |
| Scope creep | H | H | MVP cut line. Phases gated by exit criteria. |
| Free-tier terms change | L | H | No payment method, so it fails closed. Design documented for migration ([14](14-appendix-scale-up-variant.md)). |
