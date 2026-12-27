# Research Paper Discovery Engine (RPDE): Documentation

A research-grade academic search and discovery engine for ~1M Computer Science papers, running on Cloudflare's edge **at zero cost**. It combines:
- hybrid retrieval (BM25F + dense ANN)
- a learned ranking cascade (RRF → GBDT LTR → cross-encoder)
- citation-graph intelligence
- Deep Search for complex questions (built, switched off until it passes its quality gate, [16](16-deep-search.md))

The index is a **custom storage engine**: immutable binary segments served from the CDN as static assets, plus a small mutable delta and weekly compaction.

## Documents
| # | Document | What it covers |
|---|---|---|
| 01 | [Research report](01-research-report.md) | Prior art (Semantic Scholar, Ai2 Paper Finder, Connected Papers), papers, data sources, benchmarks, platform limits |
| 02 | [Requirements (SRS)](02-requirements.md) | Scope, personas, FR/NFR (including the **$0** requirement), acceptance criteria |
| 03 | [**Architecture**](03-architecture.md) | **Main design.** Drivers, free-tier budget, C4 diagrams, request flows, degradation, security, scaling, repo layout |
| 04 | [Storage and index format spec](04-storage-and-index-format.md) | Normative binary formats (doc store, columns, inverted index, IVF, CSR graph, ID map), D1 + DO schemas, size budget |
| 05 | [Data pipeline](05-data-pipeline.md) | Sourcing, normalisation, dedup, local-GPU embeddings + parity, graph metrics, index build, daily delta, weekly compaction, licensing |
| 06 | [Search and ranking](06-search-ranking.md) | Query parsing, candidate generation, RRF, features, LTR, rerank, Deep/Ask, CPU and neuron budgets |
| 07 | [API spec](07-api-spec.md) | Worker API (`/v1`, RFC 9457 errors) + static index paths |
| 08 | [Evaluation plan](08-evaluation-plan.md) | Retrieval ablations, storage-engine experiments, budget/latency tests, CI gates |
| 09 | [Deployment and ops](09-deployment-ops.md) | Free resources, wrangler config, CI/CD, migrations, observability, SLOs, runbooks, $0 guarantee |
| 10 | [Roadmap and risks](10-roadmap.md) | MVP cut line, phases with exit criteria, report checklist, risk register |
| 11 | [Decision log](11-decision-log.md) | ADRs with status (current + superseded) |
| 12 | [Advanced techniques](12-advanced-techniques.md) | Research catalogue of upgrades and their zero-cost implementation (§0.1) |
| 13 | [Engineering standards](13-engineering-standards.md) | TS/Python/SQL standards, Workers rules, testing, security, git workflow, review checklist, Definition of Done |
| 14 | [Appendix: scale-up variant](14-appendix-scale-up-variant.md) | Paid managed-services design (not built). Migration path. |
| 15 | [Ranker training data: research and plan](15-ranker-training-research.md) | How Semantic Scholar, Bing and the IR literature get ranking labels without click logs; why citation-derived labels failed (ADR-034); the judged-query plan |
| 16 | [Deep Search: design](16-deep-search.md) | Multi-query search with citation following and graded results, run by the browser; models, limits, cost per run, ship gate |
| 17 | [Demo script](17-demo-script.md) | Six-minute walk through the live site, what to say, backup plan and likely questions; `pnpm --filter @rpde/web demo` rehearses it |

**Reading order:** 03 → 04 → 06 → 05 → 13, then the rest as needed.

## Architecture at a glance
```mermaid
flowchart LR
  B[Browser SPA + index reader] -->|search retrieval, paper, graph: free static reads| SA[(Static assets: index vN)]
  B -->|query vector, ranking, reranking| W[Worker - 10 ms CPU]
  W --> SA
  W --> D1[(D1: new papers)]
  W --> AI[Workers AI - 10k neurons/day]
  W --> DO[Durable Object: Budget]
  GA[GitHub Actions weekly compaction] -->|build + deploy index vN+1| SA
  KG[Local GPU embeddings] --> HF[(Private GitHub releases)] --> GA
```

## Phase-0 assumptions to verify first
1. **Worker CPU** of the search path stays ≤ 9 ms p99 on realistic data.
2. **Static assets:** total size limits, Worker reads via the `ASSETS` binding, edge caching.
3. D1 FTS5 behaviour on the free plan (delta segment).
4. Workers AI neuron cost of the chosen embedder and the reranker.
5. Local GPU ↔ Workers AI embedding parity (mean cosine ≥ 0.99).
6. OpenAlex S3 Parquet scan feasibility on free compute.
7. DO alarms + WebSocket hibernation on the free plan.
