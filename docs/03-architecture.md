# 03 — System Architecture

> **Status:** Current architecture (v2, "zero-cost"). **Hard constraint: $0.** Workers Free plan only, free external compute, no paid services, no payment method required.
> Related: storage formats [04](04-storage-and-index-format.md) · pipeline [05](05-data-pipeline.md) · ranking [06](06-search-ranking.md) · API [07](07-api-spec.md) · evaluation [08](08-evaluation-plan.md) · ops [09](09-deployment-ops.md) · standards [13](13-engineering-standards.md) · decisions [11](11-decision-log.md). The paid alternative is kept as an appendix in [14](14-appendix-scale-up-variant.md).

---

## 1. Architectural drivers

| Driver | Source | Architectural response |
|---|---|---|
| **$0 operating cost** | Project constraint | Free-tier-only design. Every resource has an explicit budget (§3). Features degrade instead of billing. |
| **Hybrid, learned ranking quality** | [01](01-research-report.md), [02](02-requirements.md) | BM25F + dense ANN → RRF → GBDT LTR → cross-encoder |
| **~1M papers, read-mostly** | Corpus analysis | Immutable, prebuilt index segments + a small mutable delta (LSM-style) |
| **10 ms CPU per Worker invocation** | Workers Free | Binary formats, precomputed impacts, bounded candidate sets, work pushed to the browser and CDN |
| **100k Worker requests/day** | Workers Free | Read-only views (paper, graph, suggest) bypass the Worker entirely |
| **10k Workers AI Neurons/day** | Workers AI Free | `BudgetDO` with per-feature daily allocations. Bulk embedding is offline on free GPUs. |
| **Course: database depth** | Course goal | We implement the storage engine: hash-partitioned inverted index, IVF vector index, columnar feature store, CSR graph, LSM compaction |

## 2. Principles
1. **Precompute offline, serve statically, compute minimally.** O(corpus) work happens offline. The Worker does only O(candidates) work.
2. **The CDN is the database for immutable data.** The index is a versioned set of static assets: free, unlimited, edge-cached and atomically deployed.
3. **The browser is a first-class query executor** for read-only lookups (paper pages, graph traversal, autocomplete).
4. **Budgets are part of the design.** CPU, requests, neurons, D1 writes and files are budgeted, enforced and monitored.
5. **Graceful degradation.** Every optional stage (dense, rerank, delta, LLM) has a fallback, and responses say what was degraded.
6. **Everything measured.** Each stage emits timings and counters. Ranking changes are gated by offline evaluation.

## 3. Resource budget (Workers Free, verified 2026-12-22, recheck in Phase 0)

| Resource | Free limit | Our allocation |
|---|---|---|
| Worker requests | 100,000/day | ≤ 60k searches + ≤ 10k other (auth, library, deep) + headroom |
| Worker CPU | 10 ms/invocation (I/O wait excluded) | Search path target ≤ 8 ms p99 ([06](06-search-ranking.md) §9) |
| Subrequests | **50 per invocation, and asset reads count** (spike 02) | ≤ 30 asset reads + ≤ 3 AI + 1 D1 + 1 DO per search (ADR-025, proposed) |
| Static assets | 20,000 files/version, 25 MiB/file, requests free and unlimited | ~19k files, ~1.9 GB index + SPA ([04](04-storage-and-index-format.md) §2) |
| D1 | 5 GB total, **5M rows read/day**, **100k rows written/day** | Writes: delta ≤ 20k/day (3 rows/paper measured), users/libraries ≤ 5k/day. Reads: ≤ 60 rows/search average via packed vectors, a match guard and edge caching (ADR-022). |
| Durable Objects (SQLite) | 5 GB, 5M reads / 100k writes per day | Budget counters, Deep Search state, event aggregation |
| KV | small daily write quota | Feature flags only (≤ 10 writes/day) |
| Workers AI | 10,000 Neurons/day | Embeddings ~1,300 · rerank ~2,800 · Deep/Ask ~5,500 · reserve ~400 ([06](06-search-ranking.md) §10, measured in spike 04) |
| GitHub Actions | free on public repos | Weekly compaction, CI, daily canary |
| Developer PC | RTX 4060 (8 GB), 16 GB RAM | One-time bulk embedding, LLM judging, model training (ADR-023) |
| Hugging Face Datasets | free hosting | Durable corpus Parquet + vectors (see licensing note in [05](05-data-pipeline.md) §9) |

Not used: Vectorize (5M stored dims ≈ 4.9k papers), R2 (may need a payment method on file), Containers, Pipelines, Email (not free or not needed).

## 4. System context (C4 level 1)

```mermaid
flowchart LR
  U[Researcher - Browser] -->|HTTPS| E[RPDE on Cloudflare Edge]
  E -->|daily delta| OA[(OpenAlex API)]
  E -->|daily OAI-PMH| AX[(arXiv export)]
  E -->|daily CSV| RW[(Crossref Retraction Watch)]
  E -->|OAuth| GHO[GitHub OAuth]
  GA[GitHub Actions - weekly compaction] -->|wrangler deploy| E
  GA <--> HF[(Hugging Face Datasets)]
  KG[Local GPU - embeddings, judging] --> HF
  GA -->|snapshot scan| OAS[(OpenAlex S3 snapshot)]
```

## 5. Containers (C4 level 2)

```mermaid
flowchart TB
  subgraph Browser
    SPA[React SPA]
    RL[index-reader lib - TS]
  end

  subgraph CF["Cloudflare Workers Free"]
    AS[(Static Assets: SPA + /idx/manifest.json + index segments)]
    W[rpde-worker: Hono API]
    BDO[BudgetDO]
    DDO[DeepSearchDO]
    EDO[EventDO]
    D1[(D1 rpde-db: delta_papers + FTS5, users, libraries)]
    AI[Workers AI]
    KV[(KV FLAGS)]
    CR[Cron Trigger daily]
  end

  SPA --> RL
  RL -->|paper, graph, suggest| AS
  SPA -->|/v1/search, /v1/deep, /v1/me| W
  W -->|ASSETS binding| AS
  W --> D1 & AI & KV & BDO & DDO & EDO
  CR --> W
```

| Container | Tech | Responsibility |
|---|---|---|
| **SPA** | React 19, Vite, TanStack Router/Query, Tailwind | UI. Calls the Worker only for search, auth, user data and Deep Search. |
| **index-reader** | TS package `@rpde/index-format` (shared with the Worker) | Decodes doc blocks, columns, CSR graph and suggest files in the browser |
| **rpde-worker** | Hono, Zod, `@hono/zod-openapi` | `/v1/*` API, cron handler, Durable Object classes |
| **BudgetDO** | SQLite DO, single global instance | Atomic daily budgets (neurons per feature, per-user quotas, IP rate limits) |
| **DeepSearchDO** | SQLite DO, one per run | Agentic search state machine driven by alarms. WebSocket progress (hibernation API). |
| **EventDO** | SQLite DO, sharded ×4 | Aggregates search/click events (counts, impressions per position). Pulled weekly by CI for learning-to-rank from clicks. |
| **D1 `rpde-db`** | SQLite | Mutable data only: delta papers, users, sessions, libraries, saved searches, deep-run results |
| **Static assets** | Workers Static Assets | The **immutable index**, versioned by deploy |
| **Offline pipeline** | Python (uv) + TS index builder (Node 22) | Data prep, embeddings, graph metrics, LTR, index build, eval |

## 6. The index as a static, versioned segment
The full specification is in [04](04-storage-and-index-format.md). In summary:

| Structure | Purpose | Read by |
|---|---|---|
| `manifest.json` | Version, build stats (N, avgdl, model IDs), file list + hashes | Worker, browser |
| Feature store (12 B/doc, columnar) | year, field, flags, impact metrics for filters + LTR | Worker (hot set, in isolate memory) |
| Inverted index | Hashed postings packs (term directory + impact-ordered heads), pruned tails, bigram phrases, title bits | Worker |
| IVF vector index | Projection + centroids (hot set), clusters with binary codes + int8 vectors | Worker |
| Card store (blocks of 512) | Title, first authors, venue, year, snippet | Browser (result cards), Worker (separate rerank call) |
| Doc store (blocks of 512) | Full record: abstract, authors, IDs, links | Browser (paper page) |
| CSR graph (out/in) + similar | Citations, references, neighbours | Browser (graph, paper page), DeepSearchDO (citation expansion) |
| ID map, suggest, authors, topics | Lookups and autocomplete | Browser |

**Read-path rule (ADR-025, measured in spike 02):** asset reads count toward the 50-subrequest cap, `Range` is ignored, and receiving data costs ~1.5–2 ms CPU per MB. The Worker therefore reads ≤ 22 files and ≤ 1.6 MB per search in ≤ 2 waves; everything used only for display is read by the browser, for free.

**Versioning:** every weekly build produces `idx/` contents for version `vN`, deployed with the Worker in one `wrangler deploy`. Code and index are therefore always consistent, and rollback is a single `wrangler rollback`.

## 7. Request flows

### 7.1 Search (step 1, one Worker invocation; step 2 is an optional rerank call)

```mermaid
sequenceDiagram
  autonumber
  participant B as Browser
  participant W as Worker
  participant BD as BudgetDO
  participant AI as Workers AI
  participant A as Static index
  participant D as D1 delta
  B->>W: GET /v1/search?q=...
  W->>W: parse + classify (query-parser)
  W->>BD: reserve(embed, rerank) + rate-limit check
  par wave A (lexical + dense)
    W->>A: hashed postings packs (≤ 12) + cluster files (8)
  and query embedding
    W->>AI: embed(query)
  and delta
    W->>D: FTS5 MATCH + packed delta vectors (1–2 rows)
  end
  opt wave B, only if a tail can change the top 300
    W->>A: ≤ 2 long-list tails
  end
  W->>W: RRF → top 150 → feature store → GBDT LTR → cluster diversify → top 20
  W-->>B: JSON (doc ids, scores, rerank_token?, server-timing)
  B->>A: card blocks for the visible results (free, HTTP-cached)
  opt rerank_token present
    B->>W: POST /v1/search/rerank (separate invocation)
    W->>A: card blocks of the top 25
    W->>AI: bge-reranker(query, title + snippet)
    W-->>B: new order (browser reorders, marks "refined")
  end
  W--)BD: reconcile actual usage (waitUntil)
  W--)EDO: impression event (waitUntil, sampled)
```

**In the browser.** The index opens in parallel with the `/v1/search` call, so the card reads start as soon as the ids arrive. Each 512-doc card block is read once, and ids past the index's `n_docs` are skipped, so a stale id cannot fail a whole block. Query terms are highlighted by running `@rpde/tokenizer` over the title and snippet and marking every token whose term is in `query.terms`. That marks exactly the words the index matched (`retrieval`, `Retrieving`, `retrievers` for one query word), with no server work. All search state (query, filters, sort, page, explain) lives in the URL, so every results page can be linked and the back button works. New papers (`is_new`) link to their source page (`card.url`) until the weekly merge gives them a page here.

### 7.2 Paper page (zero Worker invocations)
Browser: `idmap/{hash}.bin` (only for external IDs) → `docs/b{id>>9}.bin` → `graph/g{id>>9}.bin` (out, in, sim) → neighbour titles from card blocks (deduplicated by block). Typically 5–10 static fetches, all edge-cached.

### 7.3 Graph view, reading path, citation path
Run in the browser over CSR blocks (BFS, topological ordering by PageRank). The frontier is capped at 2,000 nodes. No Worker cost.

### 7.4 Deep Search / Ask (DeepSearchDO)

```mermaid
stateDiagram-v2
  [*] --> Plan
  Plan --> Retrieve: sub-queries
  Retrieve --> Expand: merged + LTR
  Expand --> Judge: citation 1-hop
  Judge --> Refine: < 10 relevant and round < 3
  Refine --> Retrieve
  Judge --> Synthesize: mode = ask
  Judge --> Done: mode = deep
  Synthesize --> Verify: citation entailment
  Verify --> Done
  Done --> [*]
  Plan --> Failed: budget exhausted / error
```
Each state runs in a short DO invocation triggered by an alarm. LLM calls are I/O, so they don't count toward CPU. Progress streams over a hibernatable WebSocket. A run reserves its neuron estimate up front, and if the budget is exhausted the run ends with the best results so far. With **BYOK** (user-supplied LLM key, kept only in the browser and sent per request), runs bypass the shared budget.

### 7.5 Daily freshness (cron, inside the Worker)
`Cron 02:00 UTC` → harvest arXiv OAI-PMH (cs.\*, stat.ML) + OpenAlex delta + Retraction Watch diff → normalise and dedup against `idmap` → insert `delta_papers` (+ FTS5) → embed via Workers AI (~850 neurons) → store binary + int8 vectors as BLOBs. The work is chunked across several cron invocations to respect CPU limits, with progress tracked in the `ingest_state` table.

### 7.6 Weekly compaction (GitHub Actions)
Export the delta from D1 → merge into the corpus on HF → recompute graph metrics, similar papers and LTR features → build index `vN+1` → validate → eval gate → `wrangler deploy` → delete compacted delta rows. Details in [05](05-data-pipeline.md) §7.

## 8. Cross-cutting concerns

### 8.1 Caching hierarchy
| Layer | What | Notes |
|---|---|---|
| Browser HTTP cache | Index files (`Cache-Control: public, max-age=31536000, immutable`, version in the path) | Content never changes for a given version |
| CDN edge | Static assets | Automatic |
| Isolate memory (LRU, ≤ 64 MB) | Dictionary root, centroids, LTR model, hot column chunks and postings packs | Warm isolates skip most fetches |
| Query result cache | None server-side (KV write quota is too small) | The browser caches the last 50 result pages in IndexedDB |

### 8.2 Consistency
- Index: immutable per version, and code and index are deployed atomically.
- Delta: D1 read-after-write within the cron. Search merges base + delta, and duplicates are removed by internal ID / alias.
- Compaction: delta rows are deleted only **after** the new version is live, so papers never go missing (briefly they may appear twice, then get deduplicated).
- User data: single D1 primary (no replicas needed at this scale).

### 8.3 Degradation matrix
| Failure / exhaustion | Behaviour | Response flag |
|---|---|---|
| Embed budget exhausted or AI error | Lexical + delta only | `degraded:["dense"]` |
| Rerank budget exhausted | LTR order | `degraded:["rerank"]` |
| D1 error/timeout (300 ms) | Base index only | `degraded:["delta"]` |
| Asset fetch failure (single file) | Skip that cluster/pack, log it | `partial:true` |
| CPU guard (work-unit counter over budget) | Stop candidate expansion early | `degraded:["depth"]` |
| Deep budget exhausted | 429 with `retry-after` to 00:00 UTC, or use BYOK | — |
| Daily request cap reached (Cloudflare 1027 error) | SPA shows "search paused, paper browsing still works" (static paths keep working) | — |

### 8.4 Security
GitHub OAuth (state + PKCE), HttpOnly/Secure/SameSite=Lax session cookie, sessions in D1, CSRF protection via SameSite + origin check, strict CSP, Turnstile on Deep/Ask, per-IP and per-user rate limits in BudgetDO, Zod validation with bounds, the FTS5 query compiled from the AST (never raw input), and no secrets in the browser except the user's own BYOK key. Details are in [13](13-engineering-standards.md) §8.

### 8.5 Observability
Structured JSON logs with `request_id`, `index_version`, per-stage timing, `work_units` and degraded flags. The `Server-Timing` header shows stage timing in the browser. A daily **canary** GitHub Action runs 20 fixed queries against production and records nDCG + latency (failures open an issue). `/v1/health` and `/v1/admin/status` report budgets, delta size and index version.

## 9. Capacity and scaling
| Dimension | v1 | Ceiling on Free | Scale-up path |
|---|---|---|---|
| Papers | ~1M | ~1.1–1.2M (file-count bound) | Merge structures into fewer files (doc blocks embed CSR/sim), 1024-doc blocks → ~2M. Beyond that, see [14](14-appendix-scale-up-variant.md). |
| Searches/day | — | ~60k (request cap), ~1k reranked (neurons) | Rerank only when the QPP predicts benefit ([06](06-search-ranking.md) §7) |
| Deep runs/day | — | ~7 (gpt-oss-20b) to ~30 (3B model) shared | BYOK unlimited |
| New papers/day | ~1.5k | ~5k (D1 write budget) | Twice-weekly compaction |

## 10. Technology stack
| Layer | Choice | Why |
|---|---|---|
| Language (edge, web, index builder) | TypeScript 5.x, `strict` | One language for the format writers and readers. No tokenizer skew. |
| Edge framework | Hono + Zod + `@hono/zod-openapi` | Small, fast, OpenAPI generated from schemas |
| Frontend | React 19 + Vite + TanStack Router/Query + Tailwind + sigma.js | Mature, static-hostable |
| Data/ML (offline) | Python 3.12, uv, DuckDB, Polars, NumPy/SciPy, faiss-cpu (k-means), LightGBM, sentence-transformers | Best ecosystem for batch data + ML |
| Monorepo | pnpm workspaces + Turborepo | Cached builds, task graph |
| Quality | Biome (lint+format), tsc, Vitest + `@cloudflare/vitest-pool-workers`, fast-check, Playwright; ruff, mypy, pytest | See [13](13-engineering-standards.md) |
| CI/CD | GitHub Actions | Free on public repos |

## 11. Repository layout
```
rpde/
├─ apps/
│  ├─ web/                    # React SPA (built into worker assets)
│  └─ worker/                 # Hono API, cron, Durable Objects, wrangler.jsonc
├─ packages/
│  ├─ index-format/           # binary format spec constants, readers (worker+browser), writers (node)
│  ├─ codecs/                 # varint, bit-packing, front-coding, binary/int8 vector ops
│  ├─ tokenizer/              # normaliser, tokenizer, stopwords, stemmer, bigrams
│  ├─ query-parser/           # fielded syntax → AST → plan (+ FTS5 compiler for the delta)
│  ├─ ranking/                # RRF, features, GBDT evaluator, diversification, blend
│  ├─ budget/                 # budget types + client for BudgetDO
│  └─ contracts/              # Zod schemas shared by API and SPA (source of OpenAPI)
├─ tools/
│  ├─ index-builder/          # Node CLI: parquet → /idx/vN
│  └─ bench/                  # CPU/work-unit benchmarks in workerd
├─ pipeline/                  # Python: ingest, dedup, embed, graph, ltr, eval (uv project)
├─ infra/                     # scripts: create D1/KV, seed, secrets checklist
├─ docs/                      # this documentation
└─ .github/workflows/         # ci.yml, compaction.yml, canary.yml, codeql.yml
```
