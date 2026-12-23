# 07 — API Specification (v1)

Two surfaces:
1. **Worker API** (`/v1/*`): dynamic, counts toward the 100k requests/day. Defined with Zod in `packages/contracts`. The **OpenAPI 3.1** document is generated at build time (`/v1/openapi.json`).
2. **Static index** (`/idx/*`): immutable binary files read directly by the browser through `@rpde/index-format`. These cost nothing. The format is specified in [04](04-storage-and-index-format.md).

## 1. Conventions
| Topic | Rule |
|---|---|
| Versioning | URL prefix `/v1`. Breaking changes → `/v2`. Deprecations announced via `Deprecation` and `Sunset` headers. |
| Formats | JSON (`application/json; charset=utf-8`). Errors use **RFC 9457** `application/problem+json`. |
| Paper keys | Stable external keys: `oa:W2741809807`, `arxiv:1706.03762`, `doi:10.48550/arxiv.1706.03762`, `s2:13756489` (Semantic Scholar corpus id, for papers with no other id). A paper's canonical key is the first of these it has, in that order, and is stored on its card (04 §5.1). Lookups also accept bare `W…` ids, DOIs and DOI URLs. Internal doc IDs are never exposed in URLs (they change per index version). |
| Pagination | `page` + `size` (≤ 50), served from the top-200 pool for search. Cursor-based for library lists. |
| Headers (response) | `X-Request-Id`, `X-Index-Version`, `Server-Timing` (`parse;dur=…, lex;dur=…, dense;dur=…, delta;dur=…, ltr;dur=…, ce;dur=…`) |
| Caching | Search responses `Cache-Control: private, max-age=60`. Feeds `public, max-age=21600`. Static index `public, max-age=31536000, immutable`. |
| Auth | Session cookie `rpde_session` (HttpOnly, Secure, SameSite=Lax). Mutating requests need the `Origin` header to match. |
| Idempotency | `PUT` and `DELETE` are idempotent. `POST /deep` accepts an `Idempotency-Key`. |

### Error example
```json
{ "type": "https://rpde.dev/problems/budget-exhausted", "title": "Daily AI budget exhausted",
  "status": 429, "detail": "Deep Search budget resets at 00:00 UTC.", "instance": "/v1/deep",
  "request_id": "01JF…", "retry_after_s": 14400 }
```
Problem types: `validation-error` (400), `unauthenticated` (401), `forbidden` (403), `not-found` (404), `rate-limited` (429), `budget-exhausted` (429), `upstream-unavailable` (503), `internal` (500).

## 2. Search
### `GET /v1/search`
| Param | Type | Default | Constraints |
|---|---|---|---|
| `q` | string | required | 1–500 chars, fielded syntax ([06](06-search-ranking.md) §2.1) |
| `mode` | `quick` \| `standard` | `standard` | |
| `year_min`, `year_max` | int | — | 1900–2100 |
| `field`, `subfield` | int (repeatable) | — | |
| `oa`, `exclude_retracted` | bool | —, `true` | |
| `type` | `article` \| `preprint` \| `proceedings` | — | |
| `min_citations` | int | — | ≥ 0 |
| `sort` | `relevance` \| `citations` \| `recent` \| `influential_now` \| `seminal` | `relevance` | re-sorts within the relevance pool |
| `page`, `size` | int | 1, 20 | size ≤ 50 |
| `explain` | bool | false | |

Response `200`:
```json
{
  "index_version": 13,
  "query": { "raw": "…", "class": "nl_question", "terms": ["…"], "filters": {} },
  "degraded": [], "partial": false,
  "pool": 200, "page": 1, "size": 20,
  "results": [{
    "doc": 731845, "is_new": false, "card": null,
    "explain": { "lex_rank": 3, "dense_rank": 1, "rrf": 0.0323, "ltr": 2.71, "ce": 0.94, "final": 1.88,
                 "top_features": [{ "name": "title_coverage", "contribution": 0.61 }] }
  }],
  "facets": { "year": [[2017, 12]], "field": [[17, 160]] },
  "rerank_token": "v1.eyJxIjoi…"
}
```
Result cards are **not** in the response for base-index papers (ADR-025): the browser reads them from `/idx/vN/card/c{doc>>9}.bin`, which is free and HTTP-cached, and highlights query terms itself. Delta papers (`is_new: true`) are not in the static index yet, so their `card` is included inline from D1: `{ "title", "authors", "n_authors", "venue", "year", "cites", "snippet", "is_oa", "retracted", "url" }`, where `url` is the source page (DOI, then arXiv, then OpenAlex) or null. `rerank_token` is present only when query performance prediction says reranking will help and the budget allows it.

**`degraded` values** (the search still answers; each names what is missing):
| Value | Meaning |
|---|---|
| `dense` | the query embedding failed or timed out (1.5 s); results are lexical only |
| `dense_budget` | the daily `embed_query` neuron bucket is empty; results are lexical only |
| `lexical`, `delta`, `navigational` | that candidate source failed (logged with the request id) |
| `delta_lexical` | the match guard skipped new papers' full-text search (the query is too common, ADR-022) |
| `warming` | some candidates' feature chunks were not loaded yet in this isolate (doc 04 §2.3); their filters are checked as soon as they are |
| `partial-exclusion` | a negated term's tail could not be read within the tail quota (doc 04 §7.6) |
| `ltr` | `mode=standard` was asked for but the index has no LTR model yet; the fused order is returned |

`partial: true` means the per-search read budget (doc 04 §2.1) stopped a candidate source early. `query.warnings` lists filters that could not be applied exactly: `type=proceedings` is approximated as "not a preprint", and `min_citations` compares quantised log counts, so papers up to one quantisation step below the threshold can pass. `cites:`/`citedby:` clauses are only evaluated by Deep Search. With `explain=true` the response also carries per-result ranks and RRF scores, and a `stats` object (asset reads and bytes, engine counters, delta rows read).

### `POST /v1/search/rerank`
Body `{ "rerank_token": string }`. The token is an HMAC over the query, the top-25 doc ids, `index_version` and a 2-minute expiry, so it can only rerank that result list, once. Response `200 { "order": [doc, …], "ce": [score, …] }`; `409` for an expired or reused token; `429` (`budget-exhausted`) when the rerank bucket is empty. The browser keeps the original order on any error.
```json
{ "order": [731845, 120334, 98120], "ce": [0.94, 0.88, 0.71] }
```
`is_new: true` marks delta papers (not yet in the base index). Facets are computed over the top-200 pool and labelled "in top results" in the UI.

## 3. Deep Search and Ask
| Endpoint | Description |
|---|---|
| `POST /v1/deep` | Body `{ "question": string(10–1000), "mode": "deep" \| "ask", "filters"?: {...}, "turnstile": string, "byok"?: { "provider": "...", "model": "..." } }` with header `X-BYOK-Key` (optional, never logged or stored). Returns `202 { "run_id", "ws": "/v1/deep/{run_id}/ws" }`. Requires a session. |
| `GET /v1/deep/{run_id}/ws` | WebSocket. Server events: `plan`, `round`, `candidates`, `judged`, `answer_draft`, `verified`, `done`, `error`. Each event is `{ "type", "seq", "data" }`. |
| `GET /v1/deep/{run_id}` | Persisted result: ranked papers with reasons, and for Ask: answer sentences + citations + support status. |
| `GET /v1/budget` | Public remaining-budget summary: `{ "rerank_pct": 63, "deep_runs_left_today": 9 }` |

## 4. Paper data (static: browser reads the index directly)
| Need | Static path(s) |
|---|---|
| Resolve key → doc ID | `/idx/vN/idmap/{hh}.bin` |
| Result card (title, first authors, venue, year, cites, snippet) | `/idx/vN/card/c{id>>9}.bin` |
| Paper record | `/idx/vN/docs/b{id>>9}.bin` |
| References, citations, similar | `/idx/vN/graph/g{id>>9}.bin` |
| Author / topic / venue | `/idx/vN/ent/…` |
| Autocomplete | `/idx/vN/suggest/{prefix}.bin` |

### `GET /v1/papers/{key}` (Worker, optional)
The same data as JSON for **third-party API consumers** (the SPA does not use it). Rate-limited to 30/min per IP. `?include=refs,cites,similar`. Delta papers are served from D1.

### `GET /v1/papers/{key}/cite?format=bibtex|ris|csl`
Citation export, generated in the browser for static papers. The Worker endpoint exists for scripts.

## 5. Auth and user data
| Endpoint | Description |
|---|---|
| `GET /v1/auth/github` | Starts OAuth (state + PKCE stored in a short-lived signed cookie) |
| `GET /v1/auth/github/callback` | Exchanges the code, upserts the user, sets the session cookie, redirects |
| `POST /v1/auth/logout` | Deletes the session |
| `GET /v1/me` | Profile + role |
| `DELETE /v1/me` | Deletes the account and all user data (cascade) |
| `GET /v1/me/export` | JSON export of all user data |
| `GET/POST /v1/libraries` | List / create |
| `GET/PATCH/DELETE /v1/libraries/{id}` | Read / rename, make public / delete |
| `PUT/DELETE /v1/libraries/{id}/items/{key}` | Add / remove a paper (idempotent) |
| `GET /v1/feed` | Personalised recommendations from the library vectors ([06](06-search-ranking.md) §11) |
| `GET/POST/DELETE /v1/saved-searches` | Manage saved searches. Each has a private `feed_url`. |
| `GET /v1/feeds/{feed_token}.xml` | Atom feed of new matching papers (no cookie, token-authenticated) |
| `POST /v1/events` | Batched client events `[{type: impression\|click\|save, qh, key, pos, ts}]` (≤ 50, sent with `sendBeacon`). Aggregated in EventDO. |

## 6. Operations
| Endpoint | Auth | Description |
|---|---|---|
| `GET /v1/health` | public | `{ status, index_version, delta_count, delta_oldest, budgets }` |
| `GET /v1/admin/status` | admin role | Budgets by bucket, ingest watermarks, cron progress, CPU p50/p99 (sampled) |
| `GET /v1/admin/export/delta` | admin or CI token | Streams delta rows (NDJSON) for compaction |
| `GET /v1/admin/export/events?since=` | admin or CI token | Aggregated events for the ULTR pipeline |
| `POST /v1/admin/compaction/complete` | CI token | `{ index_version, max_delta_id }` → purge the delta and write `compaction_log` |

The CI token is an HMAC-signed bearer token (secret `CI_TOKEN_SECRET`), with a narrow scope and a 1-hour expiry, minted inside the workflow.

## 7. Rate limits (enforced in BudgetDO)
| Class | Anonymous (per IP) | Signed-in (per user) |
|---|---|---|
| `/v1/search` | 30/min, 1,000/day | 90/min, 3,000/day |
| `/v1/search/rerank` | 1 per `rerank_token` (tokens are only issued with searches) | same |
| `/v1/papers/*` (API) | 30/min | 60/min |
| `/v1/deep` | not allowed | 3 runs/day (unlimited with BYOK, still 20/day) |
| `/v1/events` | 60/min | 120/min |
| `/v1/feeds/*` | 10/min per token | — |
