# 09 — Deployment, Operations and the $0 Guarantee

## 1. Resources (all on Workers Free, no payment method)
| Resource | Name | Notes |
|---|---|---|
| Worker (+ static assets) | `rpde` | API, cron, Durable Objects, SPA + index assets |
| D1 | `rpde-db` | New papers, caches (planned: users) ([04](04-storage-and-index-format.md) §13) |
| Durable Objects (SQLite) | `BudgetDO` | Free plan supports SQLite-backed DOs only |
| Workers AI | binding `AI` | 10k neurons/day, enforced by BudgetDO |
| Domain | `rpde.<account>.workers.dev` | Free |
| GitHub | code repository + Actions | Free. Private today; the weekly job needs it public, because the free 16 GB runners are only for public repositories |
| GitHub (private data repository) | Releases `index-vN`: corpus, vectors, similar papers | Free |
| Developer PC | bulk embedding, judging, training (RTX 4060) | Free (own hardware) |

### 1.1 Never enable (would cost money or require billing)
Workers Paid, R2 (needs a payment method on file), Vectorize beyond the free tier, Containers, Pipelines, Logpush, Email sending, paid Zero Trust seats, a custom domain purchase.
**Guardrail:** no payment method on the Cloudflare account, so paid usage is impossible and free-tier overages fail closed (errors, not bills). The design treats those errors as degradations (§8.3 of [03](03-architecture.md)).

## 2. Configuration
[`apps/worker/wrangler.jsonc`](../apps/worker/wrangler.jsonc) is the only configuration file, with its reasons in comments: one Worker, its static assets, `rpde-db`, Workers AI, `BudgetDO` and the two-minute cron. Only `/v1/*` runs the Worker; the app and the index are free asset requests.

**Secrets** (`wrangler secret put`, never committed; `.dev.vars` is git-ignored):
| Name | Purpose | Without it |
|---|---|---|
| `RERANK_KEY` | Signs rerank and Deep Search tokens | Search works, without reranking or Deep Search |
| `ADMIN_TOKEN` (≥ 32 characters) | Opens `/v1/admin/status` | That endpoint answers 404 |

**Switches** (Worker variables, unset by default): `INGEST_PAUSED=1` and `EMBED_PAUSED=1` stop either half of the daily job. `DELTA_SEARCH_ENABLED=1` includes the collected papers in searches (ADR-050); it is `0` in `wrangler.jsonc` (ADR-056). `DEEP_ENABLED=1` switches Deep Search on ([16](16-deep-search.md)).

## 3. Environments
| Env | Index | Data | Purpose |
|---|---|---|---|
| `development` (`pnpm --filter @rpde/worker dev`) | the sample index in `public/` | local D1 | Development. **AI calls reach the real Workers AI** and use the day's allowance; the automated tests use fakes |
| `production` | the live index | `rpde-db` | Live |

There is no staging site: it would share the account's daily limits with the live one. An index is tested before its deploy by the builder gates and the quality gate, and after it by the smoke test.

## 4. CI/CD (GitHub Actions)
| Workflow | Trigger | Jobs |
|---|---|---|
| `ci.yml` | PR, push to `main` and `phase-*` | Biome · generated Worker types · `tsc` · all Vitest suites (the Worker's run in workerd with AI faked) · browser tests on desktop and phone · Ruff · mypy · pytest · `pnpm audit` and `pip-audit` |
| `weekly.yml` | weekly cron + manual | [05](05-data-pipeline.md) §8.2: merge new papers → index → build → quality gate → deploy → smoke test → store output in a release → purge D1 → queue journal papers |
| `canary.yml` | daily | 20 fixed searches against production through the web app's own search module (`apps/web/scripts/canary.ts`), reranking of the first three, and one search with the date in it, whose query vector cannot come from a cache: together they notice a retired model within a day. Opens one issue on failure, adds repeats to it, closes it on recovery. Must run code that matches the deployed version, so deploy from `main`. |

Scheduled workflows run only from `main`. The browser speed test (Playwright project `perf`) is run by the author before a deploy, because its limits assume a quiet computer. Manual deploys, code-only ones too, go through one command in `apps/worker`: `pnpm deploy:site --index ../../out/full/site`. It assembles the app and the index, deploys them, runs real searches on the live site, and goes back to the previous version if they fail. (On 2026-12-26 a bare `wrangler deploy` uploaded the app without the index, and search was down for about 3 minutes.) Dependabot proposes updates weekly. Planned: CodeQL, which needs a public repository.

**Index artifact handling:** the index (~2 GB) and the pipeline output it is built from are too big for git. Each weekly run keeps the pipeline output in a release of a private GitHub repository (`index-vN`, the last three), from which the index can be rebuilt. Wrangler only uploads changed files, so code-only deploys don't re-upload the index.

## 5. Database migrations
- D1: `migrations/NNNN_description.sql`, applied with `wrangler d1 migrations apply rpde-db --remote` **before** the code deploy.
- Rules: **expand → migrate → contract**. Additive changes ship first. Destructive changes come only after the code that no longer needs them is live.
- DO schema: created with `IF NOT EXISTS` when the object starts. It holds only counters that expire within days.
- Index format: `format_version` in the headers. Readers support N and N−1 ([04](04-storage-and-index-format.md) §3.1).

## 6. Observability (free)
| Signal | Mechanism |
|---|---|
| Logs | Workers Logs (structured JSON, 20% head sampling for success, 100% for errors). Verify the free-plan retention/volume in Phase 0. |
| Per-request timing | `Server-Timing` header + `stage_ms` log fields |
| CPU | `cpuTime` from invocation logs, plus the deterministic `work_units` field |
| Budgets, daily harvest | `/status` page over `/v1/admin/status` (secret `ADMIN_TOKEN`) |
| Quality drift | Daily canary workflow → issue on regression |

### 6.1 SLOs
| SLO | Target | Window |
|---|---|---|
| Search availability (non-5xx) | 99.5% | 7 days |
| Search server latency p95 (standard) | ≤ 600 ms | 7 days |
| Paper page (static) p95 time-to-content | ≤ 800 ms | measured by Playwright in CI |
| Fresh papers searchable | ≤ 24 h after arXiv announcement | daily |
| Worker CPU per endpoint | median ≤ 5 ms, p90 ≤ 9 ms, none stopped (ADR-055) | 7 days |

## 7. Runbooks
| Situation | Action |
|---|---|
| Bad index deployed | `wrangler rollback` (restores the previous Worker + assets). The delta is still present. Open an incident issue. |
| Weekly merge failed | Before the purge step nothing was removed, so production is unaffected: fix it and re-run the workflow. If only the purge failed, run it again: `rpde weekly purge --out <dir with that release's weekly.json> --index-version N --site-url <site>`. It carries on where it stopped, and refuses if another index is live. |
| Daily request cap reached (error 1027) | Static browsing keeps working. Check `/status` and the Workers logs for one client sending most requests, and block it in the Cloudflare dashboard. |
| Neuron budget exhausted early | Check the bucket usage. Reranking stops by itself when its bucket is empty; shrink that bucket if another one needs the neurons. |
| D1 write limit hit | Pause the harvest (`INGEST_PAUSED=1`) and compact early. |
| Embedding parity broken (Workers AI changed the model) | Set `EMBED_PAUSED=1`, re-run the parity check, and if the model changed, follow the next row. |
| **Workers AI retires a model** (the daily check reports searches without vector search or reranking; the logs say `model retired`) | *Reranker:* results keep the ranker's order. Choose a model with a real call, not from the price list, run `rpde … eval rerank` and update `apps/worker/src/ai/models.ts`. *Embedder:* searches run on keywords, and no other model can stand in, because its vectors do not match the index. Choose one that Workers AI serves and has open weights; compare it as in ADR-030; run the parity check; re-embed the corpus on a GPU (about 5 hours for 1M papers); rebuild the index; retrain and test the ranker; deploy Worker and index together. |
| Security incident (leaked secret) | Rotate it with `wrangler secret put`. A new `RERANK_KEY` only voids rerank tokens and Deep Search runs in progress (at most ten minutes old). |

## 8. Cost statement
**$0/month.** Every component runs on a free tier with hard limits that fail closed. No payment method is attached. Usage headroom is tracked in [03](03-architecture.md) §3, and each limit has a documented degradation path.
