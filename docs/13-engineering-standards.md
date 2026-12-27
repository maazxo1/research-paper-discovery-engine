# 13 — Engineering Standards

These standards are **normative** for all code in the repository. CI enforces types, lint, formatting and tests; the checklist in §11 covers the rest. **Not set up yet:** pre-commit hooks, commitlint, Changesets, CodeQL, Dependabot, `madge`, Lighthouse CI, WebKit browser tests, OpenAPI, package READMEs, `docs/queries.md` and `docs/budgets.md`. Rules below that mention them describe the target.

## 1. Principles
1. **Correctness, then measurability, then speed.** Every optimisation lands with a benchmark or eval result.
2. **One source of truth.** Shared contracts (Zod schemas, the feature spec, the tokenizer, binary format constants) live in one package and are imported everywhere.
3. **Make illegal states unrepresentable.** Use branded types for IDs (`DocId`, `PaperKey`), discriminated unions for results, and exhaustive `switch` statements.
4. **Budgets are code.** CPU work units, neuron buckets and file counts are constants with tests, not tribal knowledge.
5. **Small, reversible changes.** Trunk-based development, switches in Worker variables, and atomic deploys.

## 2. Repository and tooling
| Concern | Standard |
|---|---|
| Package manager | pnpm (pinned via `packageManager`), workspaces, Turborepo task graph |
| Node | 22 LTS (`.nvmrc`). TypeScript 7 |
| Lint + format (TS/JS/JSON) | **Biome** (`biome.json`, no overrides without justification) |
| Python | **uv** (lockfile committed), Python 3.12, **ruff** (lint + format), **mypy --strict** on `pipeline/` |
| Pre-commit | `lefthook`: biome check, ruff, type-check on changed packages |
| Editor | `.editorconfig`, recommended VS Code extensions list |
| Generated files | `wrangler types` → `worker-configuration.d.ts` (git-ignored; CI generates it before type-checking). |

## 3. TypeScript standards
- `tsconfig` base: `"strict": true, "noUncheckedIndexedAccess": true, "exactOptionalPropertyTypes": true, "noImplicitOverride": true, "verbatimModuleSyntax": true, "isolatedModules": true`.
- **No `any`** (Biome `noExplicitAny` error). Use `unknown` + Zod at boundaries.
- **Validate at every trust boundary:** HTTP input (Zod), D1 rows (row schemas), manifest JSON, external API payloads (OpenAlex, arXiv, LLM JSON output).
- **Branded IDs:** `type DocId = number & { __brand: 'DocId' }`. Conversions only through constructors that validate ranges.
- **Errors:** domain code returns `Result<T, E>` (discriminated union) for expected failures. Exceptions are for bugs only. The HTTP layer maps errors to RFC 9457 problems in **one** place (`apps/worker/src/http/problem.ts`).
- **Naming:** `camelCase` values, `PascalCase` types/classes, `SCREAMING_SNAKE` constants, file names `kebab-case.ts`. One public concept per module. `index.ts` re-exports only.
- **Imports:** packages expose explicit `exports` maps. No deep imports across packages. No circular dependencies (checked by `madge` in CI).
- **Docs:** TSDoc on every exported symbol of `packages/*`, including units and complexity for hot-path functions.

## 4. Cloudflare Workers rules
| Rule | Why |
|---|---|
| No request-scoped data in module-level mutable variables. Module scope only for immutable caches (manifest, centroids, LTR model) keyed by `index_version`. | Isolates are reused across requests |
| Durable Object state lives in DO SQLite (`ctx.storage.sql`), never in instance fields. Instance fields may only hold caches that can be rebuilt. | Objects are evicted and re-created between alarms and WebSocket events (spike 07) |
| Every non-awaited async task goes through `ctx.waitUntil()`. Floating promises are a lint error. | Work is otherwise cancelled |
| Bindings are typed via the generated `Env`. No `process.env`. | Type safety |
| Subrequest counter per request. The free plan allows 50; searches stay within 22 asset reads. | Prevents runaway fan-out |
| **Hot paths:** typed arrays, no per-item object allocation, no `JSON.parse` on index data, no regex in inner loops, `Math.clz32`/popcount helpers from `@rpde/codecs` | 10 ms CPU budget |
| Work-unit governor (`packages/ranking/governor.ts`) wraps all candidate loops | Deterministic CPU bound, testable |
| Timeouts on every I/O (`AbortSignal.timeout`): AI 1.5 s, D1 300 ms, assets 500 ms | Tail latency, degradation |
| Durable Objects: one responsibility each. Use `blockConcurrencyWhile` only for schema init. Storage access through typed repository classes. | Correctness, testability |
| Secrets only via `env`. Never log secrets, tokens or emails. | Security |

## 5. Binary format and performance-critical code
- All readers and writers live in `@rpde/index-format`. Writers are Node-only (`/writer` entry), and readers are isomorphic (Worker + browser).
- Every format has: (1) a spec section in [04](04-storage-and-index-format.md), (2) a **golden file** in `packages/index-format/test/golden/`, (3) round-trip property tests (`decode(encode(x)) == x`), (4) a fuzz test (random bytes must produce a typed error, never a hang or crash).
- Format changes: bump `format_version`, keep the N−1 reader, add an ADR, regenerate the golden files in a separate commit.
- **Benchmarks** (`tools/bench`, mitata): decode ns/posting, Hamming ns/vector, GBDT µs/doc, run in CI on a fixed fixture with **work-unit assertions** (deterministic) and wall-clock trend reporting (non-blocking).

## 6. Python standards (`pipeline/`)
- Package layout `pipeline/src/rpde_pipeline/…`. CLI via `argparse`. Each stage is a subcommand with explicit inputs/outputs (paths).
- **Pure, deterministic stages:** seeded RNG, pinned snapshot, outputs written atomically (temp file, then rename).
- DuckDB SQL lives in `.sql` files, not f-strings. Parameters are bound, never interpolated.
- Data contracts: explicit PyArrow schemas for every Parquet file, and quality gates that fail the run.
- Bulk jobs are CLI commands of the `rpde_pipeline` package (`uv run rpde …`), resumable from checkpoints. Notebooks, if any, only call the package.

## 7. SQL and data standards
- D1 migrations are numbered, forward-only and reviewed. Every table has a primary key. Foreign keys are declared, and `PRAGMA foreign_keys=ON` is checked in tests.
- Queries use prepared statements (`.bind()`) only. Hot queries are listed in `docs/queries.md` with `EXPLAIN QUERY PLAN` output, which is re-verified when indexes change.
- Timestamps are ISO-8601 UTC text. IDs are UUIDv7 for user objects.
- Use `WITHOUT ROWID` for pure key tables. `CHECK` constraints for enums and lengths.

## 8. Security standards (OWASP ASVS Level 1 baseline)
Auth, CSRF and account privacy apply once accounts exist.

| Area | Standard |
|---|---|
| Auth | GitHub OAuth with `state` + PKCE. Session tokens are 256-bit random, stored as SHA-256 hashes. Cookie `HttpOnly; Secure; SameSite=Lax; Path=/`. 30-day sliding expiry. |
| CSRF | SameSite cookie + `Origin` check on all mutating routes |
| Input | Zod with length/range bounds. The query parser is the only path to FTS5. |
| Output | React escaping. Snippet highlighting is built from offsets, never by injecting HTML from data. |
| Headers | CSP starting from `default-src 'none'`, with scripts only from the site or by hash, and never `unsafe-inline`. Also `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, COOP, CORP and HSTS (ADR-045). Static files: `apps/web/public/_headers`; API: `src/http/protect.ts`. A browser test fails on any CSP violation. |
| Abuse | Requests per visitor and minute (rate-limit binding), daily AI share per visitor (BudgetDO), request body ≤ 48 KB |
| LLM safety | Retrieved text is wrapped as delimited data. Fixed JSON output schemas are validated. No tool execution. Answers only cite retrieved keys (enforced). |
| Secrets | Wrangler secrets + GitHub environment secrets. Rotation runbook ([09](09-deployment-ops.md) §7). |
| Supply chain | Lockfiles, Dependabot, `pnpm audit` (high) and `pip-audit` in CI, GitHub Actions pinned to a commit, minimal dependencies in `packages/*`. CodeQL once the repository is public. Accepted: CVE-2026-92786 in LightGBM 4.7.0 (memory error on a crafted model file, no fixed version yet). It runs only offline and loads only models we trained. |
| Privacy | No click tracking and no query logs tied to visitors. With accounts: `DELETE /v1/me`, export and a privacy page. |

**Threats per endpoint.** Everything is public and read-only except where a cost is named. Every row is also covered by `hostile-input.test.ts` (odd text, filters, bodies, methods) and by the visitor limit of 300 requests a minute.

| Endpoint | What an attacker could want | What stops it | Test |
|---|---|---|---|
| Static index files | Bandwidth | Free and unlimited on Cloudflare; no secrets in them | `security.spec.ts` |
| `GET /v1/search`, `/v1/search/embed` | Spend AI allowance and D1 reads | Embedding bucket and daily share per visitor (BudgetDO), vector cache, then keyword-only search | `search`, `budget-sim` |
| `POST /v1/search/rank` | CPU time | Body ≤ 48 KB, bounded candidate count | `split-search` |
| `POST /v1/search/rerank` | Free use of the reranker | Signed ticket for one search, 2 minutes, papers fixed by the signature, daily share | `rerank` |
| `POST /v1/deep/*` | Free use of a language model | Off by default; signed run with step and size limits, own bucket, runs per visitor and day | `deep` |
| `GET /v1/papers/*`, lookups | Injection | Bound SQL parameters; the query parser is the only path to FTS5 | `hostile-input` |
| `GET /v1/admin/status` | Usage figures | Token compared in constant time; 404 without a configured token | `status` |


## 9. Testing strategy
| Layer | Tooling | What | Target |
|---|---|---|---|
| Unit | Vitest | codecs, tokenizer, parser, ranking math, budget logic | ≥ 90% lines in `packages/*` |
| Property / fuzz | fast-check | parser never throws, codec round-trips, format readers reject garbage | required for every codec/format |
| Golden | Vitest snapshots of binary files and ranking outputs | format stability, ranking determinism | required |
| Parity | Vitest + pytest cross-checks | features (Py ↔ TS), GBDT (LightGBM ↔ TS), tokenizer (builder ↔ worker), embeddings (local GPU ↔ Workers AI) | required, must pass to deploy |
| Integration | `@cloudflare/vitest-plugin` (real workerd, D1, DOs; AI mocked) | routes, DO state machines, migrations, degradation paths | all routes |
| E2E | Playwright (Chromium, desktop and mobile) against a built site | search, paper page, graph, reading path, status | critical journeys |
| Accessibility | `@axe-core/playwright` | no serious/critical violations | WCAG 2.2 AA |
| Eval | `pipeline eval` | quality gates ([08](08-evaluation-plan.md) §9) | — |
| Chaos | integration tests with fault-injection bindings (AI throws, D1 timeout, asset 404) | correct `degraded` flags and responses | all degradation rows of [03](03-architecture.md) §8.3 |

Tests are deterministic: fixed seeds, frozen clocks (`vi.useFakeTimers`), no network (MSW for external APIs).

## 10. Git workflow
- **Trunk-based:** short-lived branches `feat/…`, `fix/…`, `perf/…`, `docs/…`, `chore/…`, merged by squash.
- **Conventional Commits** (`feat(ranking): add adaptive rerank`), enforced by commitlint. Changelogs are generated with Changesets for versioned packages.
- **PR template:** what/why, linked issue/ADR, test evidence, eval/bench deltas for ranking or perf changes, screenshots for UI, a checklist from §11.
- `CODEOWNERS` for `packages/index-format`, `packages/ranking`, `migrations/`.
- Risky changes go behind a Worker variable, off by default.

## 11. Code review checklist
- [ ] Inputs validated at the boundary, and errors mapped to problem types
- [ ] No floating promises. `waitUntil` is used for background work.
- [ ] Hot-path code: no allocations in loops, governed by work units, benchmark attached
- [ ] New/changed binary format: spec updated, golden file, version bump, ADR
- [ ] Budgets: CPU, subrequests, neurons and D1 writes considered and documented
- [ ] Tests at the right layer, including failure/degradation paths
- [ ] Logs are structured, include no secrets/PII, and have useful fields
- [ ] Docs updated (spec, API, ADR, README)
- [ ] Accessibility checked for UI changes (keyboard, labels, contrast)

## 12. Frontend standards
- React function components, TanStack Router (type-safe routes) and TanStack Query (server state). No global stores unless justified.
- Search runs on the main thread in short steps that yield to the browser: at most 50 ms of script per frame at 4× CPU slowdown (ADR-031).
- Performance budgets: initial JS ≤ 180 KB gzip, LCP ≤ 2.5 s on Fast 3G emulation (Lighthouse CI), route-level code splitting, and the graph library loaded lazily.
- Accessibility: WCAG 2.2 AA, full keyboard navigation (`/` focuses search, arrow keys move through results), visible focus, `aria-live` for result counts, reduced-motion support, a textual alternative to the graph view (table).
- `apps/web/e2e/a11y.spec.ts` checks every page and state on desktop and phone: all axe rules, 400% zoom, each keyboard stop (visible, marked, uncovered, at least 24 px), focus and announced title after a page change, headings, landmarks and reduced motion. Nobody has listened to it with a real screen reader.
- URL is the state: every search, filter and paper view is shareable and deep-linkable.

## 13. Documentation standards
- Docs-as-code in `docs/`, reviewed like code. Diagrams in Mermaid.
- **ADRs** for every decision that is hard to reverse (format, storage, model, external dependency), using the template in [11](11-decision-log.md).
- Every package has a README: purpose, API, invariants, performance notes.
- `docs/queries.md` (D1 query plans) and `docs/budgets.md` (live budget numbers) are kept current.

## 13a. Versioning
| Artifact | Scheme |
|---|---|
| Packages | SemVer via Changesets |
| HTTP API | URL major (`/v1`) |
| Index format | `format_version` (integer) in headers + manifest |
| Index data | `index_version` (monotonic per compaction) |
| LTR model | `ltr-YYYY-MM-DD` + git SHA |
| Tokenizer | SemVer. A major bump requires an index rebuild. |

## 14. Definition of Done
A change is done when it:
1. is merged to `main` with green CI (types, lint, tests, parity, eval/bench gates where applicable),
2. has docs/ADR/spec updates where behaviour or contracts changed,
3. is deployed to production (or flagged off) with no SLO or budget regression on the next canary,
4. has observability: logs/metrics exist to detect if it breaks.
