# 09 — Deployment, Operations and the $0 Guarantee

## 1. Resources (all on Workers Free, no payment method)
| Resource | Name | Notes |
|---|---|---|
| Worker (+ static assets) | `rpde` | API, cron, Durable Objects, SPA + index assets |
| Worker (staging) | `rpde-staging` | Small index (50k papers). **Shares the account's 100k requests/day**, so it is used sparingly. |
| D1 | `rpde-db`, `rpde-db-staging` | Delta + users ([04](04-storage-and-index-format.md) §13) |
| Durable Objects (SQLite) | `BudgetDO`, `DeepSearchDO`, `EventDO` | Free plan supports SQLite-backed DOs only |
| KV | `FLAGS` | Feature flags only |
| Workers AI | binding `AI` | 10k neurons/day, enforced by BudgetDO |
| Turnstile | widget `rpde-deep` | Free |
| Domain | `rpde.<account>.workers.dev` | Free |
| GitHub | public repo + Actions + OAuth App | Free |
| GitHub (private data repository) | Releases `index-vN`: corpus, vectors, similar papers | Free |
| Developer PC | bulk embedding, judging, training (RTX 4060) | Free (own hardware) |

### 1.1 Never enable (would cost money or require billing)
Workers Paid, R2 (needs a payment method on file), Vectorize beyond the free tier, Containers, Pipelines, Logpush, Email sending, paid Zero Trust seats, a custom domain purchase.
**Guardrail:** no payment method on the Cloudflare account, so paid usage is impossible and free-tier overages fail closed (errors, not bills). The design treats those errors as degradations (§8.3 of [03](03-architecture.md)).

## 2. `apps/worker/wrangler.jsonc`
```jsonc
{
  "$schema": "node_modules/wrangler/config-schema.json",
  "name": "rpde",
  "main": "src/index.ts",
  "compatibility_date": "2026-12-01",
  "compatibility_flags": ["nodejs_compat"],
  "assets": {
    "directory": "./public",                    // SPA build + /idx/vN (copied by CI)
    "binding": "ASSETS",
    "not_found_handling": "single-page-application",
    "run_worker_first": ["/v1/*"]               // only the API invokes the Worker; /idx and SPA are free
  },
  "observability": { "enabled": true, "head_sampling_rate": 0.2 },
  "d1_databases": [{ "binding": "DB", "database_name": "rpde-db", "database_id": "<id>", "migrations_dir": "migrations" }],
  "kv_namespaces": [{ "binding": "FLAGS", "id": "<id>" }],
  "ai": { "binding": "AI" },
  "durable_objects": { "bindings": [
    { "name": "BUDGET", "class_name": "BudgetDO" },
    { "name": "DEEP",   "class_name": "DeepSearchDO" },
    { "name": "EVENTS", "class_name": "EventDO" }
  ]},
  "migrations": [                                     // one tag per release that adds classes
    { "tag": "v1", "new_sqlite_classes": ["BudgetDO"] },                    // Phase 2
    { "tag": "v2", "new_sqlite_classes": ["DeepSearchDO", "EventDO"] }      // Phase 5
  ],
  "triggers": { "crons": ["*/2 * * * *"] },   // daily new papers, one small step per run (ADR-040)
  "vars": { "ENVIRONMENT": "production", "PUBLIC_ABSTRACTS": "all" },
  "env": {
    "staging": { "name": "rpde-staging", "vars": { "ENVIRONMENT": "staging" },
                 "d1_databases": [{ "binding": "DB", "database_name": "rpde-db-staging", "database_id": "<id>" }] }
  }
}
```
**Secrets** (`wrangler secret put`): `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET`, `SESSION_HMAC_KEY`, `CI_TOKEN_SECRET`, `TURNSTILE_SECRET`, `OPENALEX_API_KEY`. None are committed, and `.dev.vars` is git-ignored.

## 3. Environments
| Env | Index | Data | Purpose |
|---|---|---|---|
| `local` | 50k-paper sample (`pnpm build:sample-index`) | local D1 (miniflare) | Development. AI calls hit the real binding (counted against the budget, so use the `AI_MOCK=1` flag for tests). |
| `staging` | 50k papers | `rpde-db-staging` | Pre-production smoke tests. Minimal traffic. |
| `production` | ~1M papers | `rpde-db` | Live |

## 4. CI/CD (GitHub Actions)
| Workflow | Trigger | Jobs |
|---|---|---|
| `ci.yml` | PR, push to `main` | Biome check · `tsc -b` · unit tests (Vitest) · Worker integration tests (`vitest-pool-workers`, AI mocked) · Python: ruff, mypy, pytest · index-format golden tests · **fast eval gate** (when ranking packages change) · Playwright E2E against `wrangler dev` with the sample index · bundle-size check |
| `deploy.yml` | push to `main` (code only) | Build SPA → fetch the **current production index** artifact (from the last compaction release) → `wrangler deploy` → smoke test |
| `weekly.yml` | weekly cron + manual | [05](05-data-pipeline.md) §8.2: merge new papers → index → build → quality gate → deploy → smoke test → store output in a release → purge D1 → queue journal papers |
| `canary.yml` | daily | 20 fixed searches against production through the web app's own search module (`apps/web/scripts/canary.ts`). Opens one issue on failure, adds repeats to it, closes it on recovery. Must run code that matches the deployed version, so deploy from `main`. |
| `codeql.yml` / Dependabot | weekly | Security scanning, dependency updates |

**Index artifact handling:** the index (~2 GB) and the pipeline output it is built from are too big for git. Each weekly run keeps the pipeline output in a release of a private GitHub repository (`index-vN`, the last three), from which the index can be rebuilt. Wrangler only uploads changed files, so code-only deploys don't re-upload the index.

**Branch protection on `main`:** PR required, 1 review (or self-review checklist for a solo developer), all CI checks green, linear history, signed commits recommended. Deploys use the GitHub `production` environment with required checks.

## 5. Database migrations
- D1: `migrations/NNNN_description.sql`, applied with `wrangler d1 migrations apply rpde-db --remote` in `deploy.yml` **before** the code deploy.
- Rules: **expand → migrate → contract**. Additive changes ship first. Destructive changes come only after the code that no longer needs them is live.
- DO schema: versioned inside each DO (`PRAGMA user_version`), migrated on first access.
- Index format: `format_version` in the headers. Readers support N and N−1 ([04](04-storage-and-index-format.md) §3.1).

## 6. Observability (free)
| Signal | Mechanism |
|---|---|
| Logs | Workers Logs (structured JSON, 20% head sampling for success, 100% for errors). Verify the free-plan retention/volume in Phase 0. |
| Per-request timing | `Server-Timing` header + `stage_ms` log fields |
| CPU | `cpuTime` from invocation logs, plus the deterministic `work_units` field |
| Budgets, daily harvest | `/status` page over `/v1/admin/status` (secret `ADMIN_TOKEN`) |
| Quality drift | Daily canary workflow → issue on regression |
| Client errors | `window.onerror` → `/v1/events` (type `client_error`, sampled) |

### 6.1 SLOs
| SLO | Target | Window |
|---|---|---|
| Search availability (non-5xx) | 99.5% | 7 days |
| Search server latency p95 (standard) | ≤ 600 ms | 7 days |
| Paper page (static) p95 time-to-content | ≤ 800 ms | measured by Playwright in CI |
| Fresh papers searchable | ≤ 24 h after arXiv announcement | daily |
| Worker CPU p99 | ≤ 9 ms | 7 days |

## 7. Runbooks
| Situation | Action |
|---|---|
| Bad index deployed | `wrangler rollback` (restores the previous Worker + assets). The delta is still present. Open an incident issue. |
| Weekly merge failed | Before the purge step nothing was removed, so production is unaffected: fix it and re-run the workflow. If only the purge failed, check `compaction_log` in D1: without a row for the version, run `rpde weekly purge` again. |
| Daily request cap reached (error 1027) | Static browsing keeps working. Check for abuse (EventDO/BudgetDO counters) and tighten the per-IP limits in `FLAGS`. |
| Neuron budget exhausted early | Check the bucket usage. Reranking stops by itself when its bucket is empty; shrink that bucket if another one needs the neurons. |
| D1 write limit hit | Pause the harvest (`INGEST_PAUSED=1`) and compact early. |
| Embedding parity broken (Workers AI model update) | Freeze the delta embedding (`EMBED_PAUSED=1`), re-run the parity check, and if the model changed, re-embed on the local GPU + rebuild the index. |
| Security incident (leaked secret) | Rotate it via `wrangler secret put`, invalidate sessions (`DELETE FROM sessions`), revoke the GitHub OAuth secret. |

## 8. Cost statement
**$0/month.** Every component runs on a free tier with hard limits that fail closed. No payment method is attached. Usage headroom is tracked in [03](03-architecture.md) §3, and each limit has a documented degradation path.
