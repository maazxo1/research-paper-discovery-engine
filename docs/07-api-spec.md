# 07 — API Specification (v1)

Two surfaces:
1. **Worker API** (`/v1/*`): dynamic, counts toward the 100k requests/day. Inputs are validated with Zod next to each route (`apps/worker/src`). An OpenAPI document is planned (Phase 6).
2. **Static index** (`/idx/*`): immutable binary files read directly by the browser through `@rpde/index-format`. These cost nothing. The format is specified in [04](04-storage-and-index-format.md).

## 1. Conventions
| Topic | Rule |
|---|---|
| Versioning | URL prefix `/v1`. Breaking changes → `/v2`. Deprecations announced via `Deprecation` and `Sunset` headers. |
| Formats | JSON (`application/json; charset=utf-8`). Errors use **RFC 9457** `application/problem+json`. |
| Paper keys | Stable external keys: `oa:W2741809807`, `arxiv:1706.03762`, `doi:10.48550/arxiv.1706.03762`, `s2:13756489` (Semantic Scholar corpus id, for papers with no other id). A paper's canonical key is the first of these it has, in that order, and is stored on its card (04 §5.1). Lookups also accept bare `W…` ids, DOIs and DOI URLs. Internal doc IDs are never exposed in URLs (they change per index version). |
| Pagination | `page` + `size` (≤ 50), served from the top-200 pool for search. Cursor-based for library lists. |
| Headers (response) | `X-Request-Id`, `X-Index-Version`, `Server-Timing` (`parse;dur=…, lex;dur=…, dense;dur=…, delta;dur=…, ltr;dur=…, ce;dur=…`) |
| Caching | `GET /v1/search` `Cache-Control: private, max-age=60`; `/v1/search/embed` `private, max-age=86400` (3600 when it lists new papers, `no-store` when there is no vector); `/v1/search/rank` `private, no-store`. `/idx/manifest.json` `public, max-age=60, must-revalidate`. Feeds `public, max-age=21600`. Static index `public, max-age=31536000, immutable`. |
| Auth | Session cookie `rpde_session` (HttpOnly, Secure, SameSite=Lax). Mutating requests need the `Origin` header to match. |
| Idempotency | `PUT` and `DELETE` are idempotent. Deep Search calls are counted per run token, so repeating one uses up a step. |

### Error example
```json
{ "type": "https://rpde.dev/problems/budget-exhausted", "title": "Daily AI budget exhausted",
  "status": 429, "detail": "Deep Search budget resets at 00:00 UTC.", "instance": "/v1/deep/plan",
  "request_id": "01JF…", "retry_after_s": 14400 }
```
Problem types: `validation-error` (400), `unauthenticated` (401), `forbidden` (403), `not-found` (404), `index-version-mismatch` (409, carries `index_version`: the live version), `rate-limited` (429), `budget-exhausted` (429), `upstream-unavailable` (503), `internal` (500).

## 2. Search
The web app searches in two calls around retrieval it runs itself (ADR-031, doc 03 §7.1): `GET /v1/search/embed` (§2.1), then `POST /v1/search/rank` (§2.2). `GET /v1/search` runs the whole search in the Worker. It is the API for clients that do not run JavaScript and the web app's fallback; to stay within Workers Free CPU it retrieves with a smaller budget (`SERVER_BUDGET`: 6 query terms, no long-list tails; doc 06 §9), so long queries can rank slightly differently from the web app.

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
| `dense` | the query embedding failed or timed out (1.5 s), or the index was built with another embedding model (ADR-030); results are lexical only |
| `dense_pending` | web app only: the keyword ranking shown while the vector side finishes; replaced by the full ranking |
| `dense_budget` | the daily `embed_query` neuron bucket is empty; results are lexical only |
| `lexical`, `delta`, `navigational` | that candidate source failed (logged with the request id) |
| `delta_lexical` | the match guard skipped new papers' full-text search (the query is too common, ADR-022) |
| `partial-exclusion` | a negated term's tail could not be read within the tail quota (doc 04 §7.6) |
| `ltr` | `mode=standard` was asked for but the index has no LTR model yet; the fused order is returned |

`partial: true` means the per-search read budget (doc 04 §2.1) stopped a candidate source early. `query.warnings` lists filters that could not be applied exactly: `type=proceedings` is approximated as "not a preprint", and `min_citations` compares quantised log counts, so papers up to one quantisation step below the threshold can pass. `cites:`/`citedby:` clauses are only evaluated by Deep Search. With `explain=true` the response also carries per-result ranks and RRF scores, and a `stats` object (asset reads and bytes, engine counters, delta rows read).

### 2.1 `GET /v1/search/embed`
`q` as in `GET /v1/search` (required, ≤ 500 characters). Returns the query vector for retrieval in the browser:
```json
{ "model": "@cf/qwen/qwen3-embedding-0.6b", "dim": 1024,
  "query_instruction": "Given a web search query, retrieve relevant passages that answer the query",
  "vector": "Xyf3pTag…", "degraded": [] }
```
`vector` is base64 of `dim` little-endian float16 values (2 KiB for 1,024 dimensions), embedded from the dense text of the parsed query. The browser uses it only if `model`, `dim` and `query_instruction` match its index manifest. Failures are values: `vector: null` with `degraded` `["dense_budget"]` (neuron bucket empty) or `["dense"]` (AI error, or the deployed index uses another model, in which case no neurons are spent). `delta_dense: { ids, scores }` lists up to 20 new papers near the query (ADR-040); it is absent when there are none. Header `X-Embed-Source: memory | d1 | ai | none`.

### 2.2 `POST /v1/search/rank`
The query string is exactly `GET /v1/search`'s (same parameters, validation and response shape). The JSON body (≤ 32 KB) carries the browser's candidates:
```json
{ "v": 13, "lex": [731845, 98120], "dense": [120334, 731845], "pins": [],
  "df": { "retriev": 8123 }, "degraded": [], "partial": false, "reads": 14, "bytes": 1187000 }
```
| Field | Rule |
|---|---|
| `v` | the index version the ids come from; if it is not the live version the answer is 409 `index-version-mismatch` (the browser reloads the manifest and retries once) |
| `lex`, `dense` | ids in engine order, or null when that engine did not run; ≤ 1,000 and ≤ 400 ids, each < `n_docs` |
| `pins` | ≤ 3 ids resolved from pasted DOIs / arXiv / OpenAlex ids |
| `df` | base-index document frequency of the query terms (the delta match guard, ADR-022); terms the server's parse of `q` does not contain are ignored |
| `degraded` | the browser's own retrieval flags: `lexical`, `dense`, `dense_budget`, `dense_pending`, `partial-exclusion`, `navigational` |
| `delta_dense` | optional; `/embed`'s `delta_dense`, passed on unchanged: ≤ 20 ids from 2³¹ with one score each. Used only together with `dense_scores` |
| `partial`, `reads`, `bytes` | read-budget outcome; `reads`/`bytes` are echoed in `stats` with `explain=true` |

Unknown fields are rejected (400). The server applies the feature-store filters, merges the D1 delta, fuses, sorts and pages exactly as `GET /v1/search` does; `stats.retrieval` is `"browser"`.

### `POST /v1/search/rerank`
Body `{ "rerank_token": string, "items": [{ "doc", "title", "snippet" }] }`, with the items being the token's docs in its order (title ≤ 300 characters, snippet ≤ 320). The token is an HMAC over the query, the first page's doc ids (at most 25) and ranker scores, `index_version` and a 2-minute expiry, so it can only rerank that result list, once. Response `200 { "order": [doc, …], "ce": [score, …], "alpha": 0.4, "neurons": 0.9, "degraded": [] }`; `409` for an expired or reused token; `429` (`rate-limited`) above 30 calls a minute. A model error, timeout or empty rerank bucket answers `200` with the original order and `degraded: ["rerank"]` or `["rerank_budget"]`. The browser keeps the original order on any error.
```json
{ "order": [731845, 120334, 98120], "ce": [0.94, 0.88, 0.71] }
```
`is_new: true` marks delta papers (not yet in the base index). Facets are computed over the top-200 pool and labelled "in top results" in the UI.

## 3. Deep Search (built, switched off)
| Endpoint | Description |
|---|---|
| `POST /v1/deep/plan` | `{ question (10–500 chars), run_token?, titles? }` → `{ queries, run_token }`. Without a token it starts a run and reserves its budget; with one it writes the second round's searches from the best titles. 429 when the budget or the visitor's daily runs are used up. |
| `POST /v1/deep/grade` | `{ run_token, papers: [{ title, abstract }] }` (≤ 10) → `{ scores: [0–3, …], degraded }`, in input order; `scores` is null when the model failed |
| `POST /v1/deep/explain` | `{ run_token, papers }` (≤ 10) → `{ reasons: [text or null, …], degraded }`, in input order |

The run token limits the calls of a run ([16](16-deep-search.md) §4); past them, or after 10 minutes, the answer is 409 `deep-run-ended`. All three answer 404 unless `DEEP_ENABLED` is `1`. While it is, `/v1/search/rank` answers `deep_search: true` and the results page offers the link.

## 4. Paper data (static: browser reads the index directly)
| Need | Static path(s) |
|---|---|
| Resolve key → doc ID | `/idx/vN/idmap/{hh}.bin` |
| Result card (title, first authors, venue, year, cites, snippet) | `/idx/vN/card/c{id>>9}.bin` |
| Paper record | `/idx/vN/docs/b{id>>9}.bin` |
| References, citations, similar | `/idx/vN/graph/g{id>>9}.bin` |
| Author / topic / venue | `/idx/vN/ent/…` (planned) |
| Autocomplete | `/idx/vN/suggest/{prefix}.bin` (the files are built; the app does not use them yet) |

### `GET /v1/papers/{key}` (Worker, optional)
The same data as JSON for **third-party API consumers** (the SPA does not use it). Rate-limited (§7). `?include=refs,cites,similar`. Delta papers are served from D1.

### `GET /v1/papers/{key}/cite?format=bibtex|ris|csl`
Citation export, generated in the browser for static papers. The Worker endpoint exists for scripts.

## 5. Auth and user data (planned, Phase 5)
None of these endpoints exists yet. The D1 tables do.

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

## 6. Operations
| Endpoint | Auth | Description |
|---|---|---|
| `GET /v1/health` | public | `{ status, environment, index_version, index_docs, start_up_searches, delta_count, delta_collected_to }`. `status` is `degraded` when D1 cannot be reached: search still works then. Two D1 rows. `start_up_searches`: 0 means the start-up warm-up failed (ADR-053). `delta_collected_to`: every arXiv paper submitted before it has been collected (null before the first run). |
| `GET /v1/admin/status` | status token | `{ now, index, budgets, new_papers, harvest, last_merge }`: AI budgets by bucket, the daily harvest's position and failures, papers waiting for the weekly merge. A handful of D1 rows. |

The status token is the Worker secret `ADMIN_TOKEN` (at least 32 characters), sent as `Authorization: Bearer …` and compared as digests in constant time, before any storage is read. While the secret is unset the endpoint answers 404. The `/status` page of the web app asks for the token and keeps it in `sessionStorage` only.

The weekly merge does not go through the API: it reads and purges the delta with `wrangler d1 execute` (ADR-042).

## 7. Rate limits
| Class | Limit | Status |
|---|---|---|
| All of `/v1/*` | 300 units a minute per visitor. A request costs 1 unit; `GET /v1/search` and `/v1/papers/*` cost 5 (60 a minute) | Rate-limit binding, per Cloudflare location, approximate |
| Query embeddings | 2,000 new ones a day per visitor; then `degraded: ["dense_budget"]` | Enforced in BudgetDO |
| `/v1/search/rerank` | 30 a minute and 1,000 a day per visitor, and once per `rerank_token`; past the daily share, `degraded: ["rerank_budget"]` | Enforced in BudgetDO |
| Workers AI calls | The day's budget of each bucket ([06](06-search-ranking.md) §10) | Enforced in BudgetDO |
| `/v1/deep/*` | 3 runs a day per visitor, and fixed calls per run ([16](16-deep-search.md) §4) | Built with Deep Search |

A visitor is an IPv4 address or an IPv6 /64 network. A 429 carries `Retry-After`. `/v1/search/*` and `/v1/deep/*` answer 403 to requests a browser marks as coming from another site (`Sec-Fetch-Site: cross-site`). Reasons and limits of this design: ADR-045.
