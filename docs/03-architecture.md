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
| GitHub releases (private repo) | free hosting | Durable corpus Parquet + vectors (see licensing note in [05](05-data-pipeline.md) §9) |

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
  GA <--> HF[(Private GitHub releases)]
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
  RL -->|search retrieval, cards, paper, graph, suggest| AS
  SPA -->|/v1/search/embed, /v1/search/rank, /v1/deep, /v1/me| W
  W -->|ASSETS binding| AS
  W --> D1 & AI & KV & BDO & DDO & EDO
  CR --> W
```

| Container | Tech | Responsibility |
|---|---|---|
| **SPA** | React 19, Vite, TanStack Router/Query, Tailwind | UI. Runs search **retrieval** itself (ADR-031) and calls the Worker only for the query embedding, ranking, auth, user data and Deep Search. |
| **index-reader** | TS packages `@rpde/index-format`, `@rpde/index-access`, `@rpde/search` (shared with the Worker) | Decodes the index files in the browser and runs the lexical and dense engines over them |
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
| Inverted index | Hashed postings packs (term directory + impact-ordered heads), pruned tails, bigram phrases, title bits | Browser (search retrieval, ADR-031); Worker for `GET /v1/search` API clients |
| IVF vector index | Projection + centroids, clusters with binary codes + int8 vectors | Browser (search retrieval, ADR-031); Worker for `GET /v1/search` API clients |
| Card store (blocks of 512) | Title, first authors, venue, year, snippet | Browser (result cards), Worker (separate rerank call) |
| Doc store (blocks of 512) | Full record: abstract, authors, IDs, links | Browser (paper page) |
| CSR graph (out/in) + similar | Citations, references, neighbours | Browser (graph, paper page), DeepSearchDO (citation expansion) |
| ID map, suggest, authors, topics | Lookups and autocomplete | Browser |

**Read-path rule (ADR-025, measured in spikes 02 and 08):** asset reads count toward the 50-subrequest cap, `Range` is ignored, and receiving data costs ~3.5–4 ms CPU per MB on Cloudflare. Retrieval over ~1.2 MB plus scoring came to ~15–20 ms of Worker CPU (spike 08), over the 10 ms Workers Free limit. So **retrieval runs in the browser** (ADR-031), where static reads are free and there is no CPU limit; the Worker only embeds the query and ranks the candidate ids. Everything used only for display is also read by the browser.

**Versioning:** every weekly build produces `idx/` contents for version `vN`, deployed with the Worker in one `wrangler deploy`. Code and index are therefore always consistent, and rollback is a single `wrangler rollback`.

## 7. Request flows

### 7.1 Search (split search, ADR-031: retrieval in the browser, two small Worker calls)

```mermaid
sequenceDiagram
  autonumber
  participant B as Browser
  participant W as Worker
  participant BD as BudgetDO
  participant AI as Workers AI
  participant A as Static index
  participant D as D1 delta
  B->>B: parse + classify (query-parser, same code as the Worker)
  par query embedding
    B->>W: GET /v1/search/embed?q=...
    W->>BD: reserve(embed_query)
    W->>AI: embed(query) (memory → D1 cache → model)
    W-->>B: float16 vector (2 KiB) + model id
  and lexical retrieval (free static reads)
    B->>A: hashed postings packs (≤ 12), then ≤ 2 tails if needed
  end
  B->>A: centroids (once per page load) + 8 cluster files
  B->>B: lexical top 300 + dense top 100 (@rpde/search)
  B->>W: POST /v1/search/rank?q=... {v, lex ids, dense ids, df}
  par
    W->>D: FTS5 MATCH + packed delta vectors (1–2 rows)
  end
  W->>W: feature store → filters → RRF → sort → facets → page
  W-->>B: JSON (doc ids, scores, facets, rerank_token?)
  B->>A: card blocks for the visible results (free, HTTP-cached)
  opt rerank_token present
    B->>W: POST /v1/search/rerank (separate invocation)
    W->>AI: bge-reranker(query, title + snippet)
    W-->>B: new order (browser reorders, marks "refined")
  end
  W--)BD: reconcile actual usage (waitUntil)
```

**Why it is split (ADR-031).** On Workers Free a request gets 10 ms of CPU. Spike 08 measured the full search inside the Worker at ~15–20 ms on Cloudflare, mostly receiving ~1.2 MB of index files and scoring them. The browser does that part instead: the files are static assets (free, unlimited, HTTP-cached and immutable per version), and the scoring code is the same `@rpde/search` package, so the results are the same. The Worker keeps what needs a server: Workers AI and its neuron budget, the D1 delta, the feature store and the rank logic.

**Progressive results.** If the vector is not back within 800 ms of the keyword list being ready, the browser ranks the keyword list alone (`degraded: ["dense_pending"]`), shows it, and replaces it when the full ranking arrives.

**Fallbacks.** If the browser cannot open the index or both engines fail, it calls `GET /v1/search`, which runs retrieval in the Worker with a smaller budget (`SERVER_BUDGET`, doc 06 §9). That endpoint also serves API clients that do not run JavaScript. If a new index is deployed between retrieval and ranking, `/rank` answers 409 `index-version-mismatch` and the browser reloads the manifest and retries once.

**Trust.** The candidate ids in the `/rank` body come from the client. They are bounded (≤ 1,000 lexical, ≤ 400 dense, ids < `n_docs`, body ≤ 32 KB) and checked against the live index version; query terms are taken from the server's own parse of `q`. A client that sends other ids can only change its own results.

**In the browser.** The index manifest and centroids are prefetched when the page is idle, so the first search starts with them in memory. Each 512-doc card block is read once, and ids past the index's `n_docs` are skipped, so a stale id cannot fail a whole block. Query terms are highlighted by running `@rpde/tokenizer` over the title and snippet and marking every token whose term is in `query.terms`. That marks exactly the words the index matched (`retrieval`, `Retrieving`, `retrievers` for one query word), with no server work. All search state (query, filters, sort, page, explain) lives in the URL, so every results page can be linked and the back button works. New papers (`is_new`) link to their source page (`card.url`) until the weekly merge gives them a page here.

### 7.2 Paper page (zero Worker invocations)
Browser: `idmap/{hash}.bin` (only for external IDs) → `docs/b{id>>9}.bin` → `graph/g{id>>9}.bin` (out, in, sim) → neighbour titles from card blocks (deduplicated by block). Typically 5–10 static fetches, all edge-cached.

**Full text.** RPDE stores abstracts, not papers. The page's "Read full paper" button opens the open-access copy, else arXiv, else the publisher's DOI page (labelled as possibly needing a subscription). Result rows marked open access link to `/read/{key}`, which looks the address up in the document block on click and forwards. Storing the address in the result cards instead would add about 10% to every search's download.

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
A cron every 2 minutes does one small step, because a scheduled Worker has 10 ms of CPU (ADR-040): read one page of 25 papers from the arXiv query API (cs.\*, stat.ML), or embed 8 stored papers with Workers AI. Pages are checked against the index's `recent-arxiv.bin` and `delta_papers`; new papers, their FTS rows and the sweep position are written in one D1 transaction. A sweep starts after 02:00 UTC and covers the last 7 days of submissions. Papers from other publishers and retraction notices arrive with the weekly merge.

### 7.6 Weekly compaction (GitHub Actions)
New papers from D1 → appended to the corpus → citation scores, clusters and similar papers updated → build index `vN+1` → builder gates → quality gate → `wrangler deploy` → smoke test → output stored → merged rows deleted from D1 → recent journal papers queued. Details in [05](05-data-pipeline.md) §8.2.

## 8. Cross-cutting concerns

### 8.1 Caching hierarchy
| Layer | What | Notes |
|---|---|---|
| Browser HTTP cache | Index files (`Cache-Control: public, max-age=31536000, immutable`, version in the path, set by `_headers`); `/idx/manifest.json` `max-age=60, must-revalidate`; query vectors (`private, max-age=86400`) | Content never changes for a given version; the deploy step refuses to reuse a version number for different files |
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
| Embed budget exhausted or AI error | Lexical + delta only | `degraded:["dense"]` / `["dense_budget"]` |
| One static index file stalls (browser) | Hedged read: a second request after 1.5 s, first answer wins; after 8 s the read fails | `partial:true` if it fails |
| Query vector slow (> 800 ms after the keyword list) | Keyword ranking shown first, replaced by the full ranking | `degraded:["dense_pending"]` |
| Browser cannot open the index, or both engines fail | Falls back to `GET /v1/search` (server retrieval, smaller budget) | as that response |
| New index deployed mid-search | `/rank` → 409; the browser reloads the manifest and retries once | — |
| Rerank budget exhausted | LTR order | `degraded:["rerank"]` |
| D1 error/timeout (300 ms) | Base index only | `degraded:["delta"]` |
| Asset fetch failure (single file) | Skip that cluster/pack, log it | `partial:true` |
| CPU guard (work-unit counter over budget) | Stop candidate expansion early | `degraded:["depth"]` |
| Deep budget exhausted | 429 with `retry-after` to 00:00 UTC, or use BYOK | — |
| Daily request cap reached (Cloudflare 1027 error) | SPA shows "search paused, paper browsing still works" (static paths keep working) | — |

### 8.4 Security
GitHub OAuth (state + PKCE), HttpOnly/Secure/SameSite=Lax session cookie, sessions in D1, CSRF protection via SameSite + origin check, strict CSP, Turnstile on Deep/Ask, per-IP and per-user rate limits in BudgetDO, Zod validation with bounds, the FTS5 query compiled from the AST (never raw input), and no secrets in the browser except the user's own BYOK key. Details are in [13](13-engineering-standards.md) §8.

### 8.5 Observability
Structured JSON logs with `request_id`, `index_version`, per-stage timing, `work_units` and degraded flags. The `Server-Timing` header shows stage timing in the browser. A daily **canary** GitHub Action runs 20 fixed searches against production the way a visitor's browser does (failures open an issue). `/v1/health` and `/v1/admin/status` report budgets, delta size and index version.

## 9. Capacity and scaling
| Dimension | v1 | Ceiling on Free | Scale-up path |
|---|---|---|---|
| Papers | ~1M | ~1.1–1.2M (file-count bound) | Merge structures into fewer files (doc blocks embed CSR/sim), 1024-doc blocks → ~2M. Beyond that, see [14](14-appendix-scale-up-variant.md). |
| Searches/day | — | ~45k (request cap; two Worker requests per search, ADR-031), ~3k reranked (neurons) | Rerank every first page until the bucket is empty, then keep the ranker's order ([06](06-search-ranking.md) §7) |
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
└─ .github/workflows/         # ci.yml, weekly.yml, canary.yml, codeql.yml
```
