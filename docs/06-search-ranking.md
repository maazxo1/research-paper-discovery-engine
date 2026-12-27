# 06 — Search, Retrieval and Ranking

## 1. The cascade

```mermaid
flowchart LR
  Q[query] --> P[Parse + classify]
  P --> N[Navigational: idmap / exact title]
  P --> L[Lexical: hashed packs, impact-ordered BM25F\ntop 300]
  P --> D[Dense: IVF nprobe 8-12, sign codes\ntop 100]
  P --> X[Delta: D1 FTS5 + packed vectors\ntop 50 + 50]
  N & L & D & X --> F[Weighted RRF → 150]
  F --> R[GBDT LTR on feature store → 30]
  R --> M[Top 20]
  M --> OUT[Response: ids + scores\n+ rerank_token if QPP says rerank helps]
  OUT -. browser renders cards, then .-> RR[POST /v1/search/rerank\nseparate invocation]
  RR --> CE[Cross-encoder on card text → blend → reorder]
```
**Where each stage runs (ADR-031).** Parsing, lexical retrieval and dense retrieval run **in the browser** over the static index files, with the same `@rpde/search` code the Worker has. The Worker embeds the query (`GET /v1/search/embed`) and ranks the candidate ids (`POST /v1/search/rank`: feature store, filters, delta, RRF, LTR, sort, facets). `GET /v1/search` still runs the whole cascade in the Worker, with a smaller retrieval budget (§9), for API clients and as the browser's fallback.

Search is **two-step** (ADR-025). Step 1 returns a ranked list as soon as LTR finishes, and the browser renders it from the card store. Step 2, while the day's rerank budget lasts (§7), is a separate request that reranks the first page. It gets its own CPU and subrequest budget, and the first results never wait for it.

| Mode | Stages | Server CPU target | Neurons/search |
|---|---|---|---|
| `quick` | parse → lexical + dense (browser) → delta → RRF (Worker) | embed ≤ 9 ms, rank ≤ 9 ms (two invocations) | ~0.03 |
| `standard` (default) | quick + LTR, then the rerank call (separate invocation); what the web app uses | ≤ 8 ms + ≤ 6 ms | ~0.9 when reranked |
| `deep` / `ask` | Run by the browser, models called through the Worker (§8) | per call ≤ 9 ms | ~115–207 per run |

## 2. Query understanding

### 2.1 Fielded syntax (`@rpde/query-parser`)
```
query   := clause+
clause  := ['-'] (field ':' value | '"' phrase '"' | term)
field   := author | title | abstract | venue | topic | year | doi | arxiv | oa | type | cites | citedby
year    := YYYY | YYYY '..' YYYY | '>' YYYY | '<' YYYY
```
The parser produces an **AST** and then a **plan**:
- `lexTerms`: tokens via `@rpde/tokenizer`, including bigrams and `a:` / `v:` fielded terms. The visitor is told about the 12-term cap only when a typed word is dropped, not when only bigrams are.
- `excludeGroups`: what a negated word or phrase excludes, as groups of terms; a paper that has every term of any group is out (`exclude.ts`, ADR-063). `-"deep learning"` gives three groups, for "deep learning", "deep learning-based" and "deep-learning". At most 8 distinct terms. They hold for the vector results too (`retrieve.ts`), and the web app also checks the title and snippet of each row.
- `nameGuesses`: in keyword queries of 2–6 plain words, each word as a possible surname (`a:vaswani`). The lexical engine uses a guess only when more papers have the word as an author than in their text, so "vaswani" counts and "attention" does not. At most 4, within the 12 terms, in the browser only (ADR-044).
- `filters`: a predicate over columns (year, field, subfield, flags), evaluated on the feature columns ([04](04-storage-and-index-format.md) §6).
- `graphFilters`: `cites:X` / `citedby:X`, resolved through graph blocks.
- `denseText`: the free text without operators.
- `deltaFts`: a safe FTS5 expression compiled from the AST (quoted tokens only). Raw user input never reaches FTS5.

Property-based tests (fast-check) guarantee that the parser never throws, that the compiled FTS5 string is always well-formed, and that `parse(print(ast)) == ast`.

### 2.2 Classification (deterministic rules, no LLM on the hot path)
| Class | Detector | Effect |
|---|---|---|
| Navigational | A pasted DOI / arXiv / OpenAlex ID, or `doi:` / `arxiv:` / `oa:` | ID map lookup → rank 1 |
| Keyword | Everything else (fewer than 6 content words) | RRF weights lexical 1.0 / dense 0.6 |
| Natural-language question | ≥ 6 tokens or interrogative / "how", "methods for" | lexical 0.5 / dense 1.0 |
| Author/venue-centric | Only `author:` / `venue:` clauses | lexical 1.0 / dense 0.3 |

A typed title needs no class: when a whole title of at least 3 words equals the query (ignoring case, accents and punctuation), the web app shows that paper first, also after reranking (`promoteExactTitle`, ADR-044). It looks only at the 20 papers of the first page, whose titles are already loaded. `GET /v1/search` returns ids without reading titles, so API clients do not get this step.

LLM query rewriting is used **only in Deep/Ask** (neuron budget).

## 3. Candidate generation

### 3.1 Lexical (base index)
Score-at-a-time over the heads in hashed packs, plus at most 2 tails ([04](04-storage-and-index-format.md) §7.6), with a work-unit budget of 200k postings and top 300 returned. IDF is **global**, because there is one index (no shard-local statistics).

### 3.2 Dense (base index)
Query embedding (Workers AI, budget bucket `embed_query`) → float query against the full-dimension int8 centroids → the nearest clusters (below) → asymmetric scoring of every candidate's 1024-bit sign code → top 100 ([04](04-storage-and-index-format.md) §8, ADR-027). The cluster files are read in wave A, in parallel with the lexical packs; the query embedding (~155 ms) overlaps with that wave.
- **How many clusters (ADR-048):** always the nearest 8. After that a cluster is opened only while it is almost as near as the nearest one: `1 − s ≤ (1 + 0.4)·(1 − s_best)`, where `s` is the cosine to the centroid. A focused query stops early and a broad one reads more. The browser opens at most 24 clusters and 1.5 MB. The server fallback keeps its fixed 8–12 clusters.
- **Filters:** applied *after* scoring via feature-store predicates. If fewer than 40 survive, probe 8 more clusters once (still under the subrequest cap). If still too few, return what we have with `partial:true`.
- **Fallback:** embed budget exhausted or AI error → skip with `degraded:["dense"]`.

### 3.3 Delta segment (D1)
Included in searches only with `DELTA_SEARCH_ENABLED=1` (ADR-050).

1. **Keywords** (`/rank`): FTS5 MATCH on any query word except filler words, ordered by `bm25(delta_fts, 3.0, 1.0, 0.5)`, top 50. Only ids and fields are read; the cards follow for the new papers on the page shown (ADR-050). A match enters the fusion only if the paper contains every such word or is also in the merged vector list, because this list's best paper is fused beside the base index's best.
2. **Vectors** (`/embed`, ADR-040): the packed sign codes are kept in memory per isolate (list re-read every 10 minutes, at most one pack loaded per request, newest first) and scanned with the base index's scorer (§3.2). The 20 nearest go to the browser with the query vector, come back in the `/rank` body, and are merged into the vector list by score, after filters. The list keeps its length, so a new paper enters only by beating a base candidate.

**Read budget (ADR-022).** D1 Free allows 5M rows read/day, and D1 counts every row a query touches. Target: **≤ 60 rows read per search on average** (60k searches ≈ 3.6M). Measured in [spike 03](spikes/spike-03-d1-fts5.md): an FTS5 MATCH reads about 2 rows per matching paper. Controls:
- **Match guard:** before step 1, estimate delta matches as `df_base(term) / N_base × N_delta` using the base index statistics (free, already loaded). If the estimate exceeds 150, check only the 20 new papers nearest to the query vector for every word of the query (ADR-054). A match still needs a place in the merged vector list. Without a query vector, skip the step (`degraded:["delta_lexical"]`).
- **Empty-delta skip:** the delta size is one row in `delta_stats` (kept by the ingest, cached per isolate for 10 minutes). While it is 0 the search sends no FTS query at all.
- **No edge cache:** the Cache API is a no-op on `*.workers.dev` (ADR-028), so delta results are not cached across requests; the guard and the empty-delta skip carry the read budget.
- **Metering:** `meta.rows_read` from every D1 result is logged and summed per day; an alert fires at 70% of the budget.

Delta BM25 scores are on a different scale from base impacts, so **only ranks** enter RRF.

### 3.4 Navigational
DOI/arXiv/OpenAlex → ID map. A hit is pinned at rank 1, and normal ranking follows.

### 3.5 Fusion: weighted RRF
`score(d) = Σ_r w_r / (k + rank_r(d))`, with k = 60 and per-class weights set by the query planner (§2.2). Ranks per list are kept as LTR features. Output: top 150.

### 3.6 Citation-seeded expansion (deep only)
Seeds = the first 20 fused results. Their graph blocks (OUT + IN) are read and papers reached from ≥ 2 seeds are added (≤ 40). Graph blocks are ~100 KB each, so this runs only in Deep Search, in the browser, not on the standard path (ADR-025).

## 4. Features (25)
| Group | Features |
|---|---|
| Lexical | `lex_rank`, `lex_score_norm`, `lex_present`, `title_coverage`, `title_all` |
| Dense | `dense_rank`, `dense_cos`, `dense_present` |
| Fusion | `rrf`, `n_lists` |
| Query | `query_terms`, `query_idf_max`, `query_class` |
| Graph/impact | `cites_log`, `velocity`, `citerank_p`, `pagerank_p`, `cite_pctl_age` |
| Venue, time, type | `venue_prior`, `age_years`, `is_oa`, `is_preprint`, `survey_title`, `has_abstract`, `retracted` |

The shipped model was trained **without the graph group**: on held-out judged queries that beat every version that used citation counts (ADR-035).

`title_coverage` and `title_all` come from the **title bits** stored next to each posting ([04](04-storage-and-index-format.md) §7.4), so they need no text. Static features come from `feat/core.bin` ([04](04-storage-and-index-format.md) §6), which holds every paper. `velocity`, `citerank_p`, `pagerank_p`, `cite_pctl_age` and `venue_prior` are not loaded for ranking: they are always missing, in training as in serving (ADR-049).

A **single feature spec** (`packages/ranking/features.json`) drives both the offline training extractor (Python reads the same JSON) and the Worker. A parity test checks identical vectors on 200 fixtures.

## 5. Learning-to-Rank
### 5.1 Labels
| Source | Construction | Notes |
|---|---|---|
| Citation-context queries | Citing sentence → cited paper (label 3), co-cited in the same paragraph (label 1) | Tried and rejected: the ranker learned popularity (ADR-034) |
| **LLM judgements (used)** | Results of 964 generated queries, graded 0–3 by Qwen3-8B on the **local GPU** (UMBRELA prompt) | Checked against public expert grades, κ 0.53 on computer science ([08](08-evaluation-plan.md) §2) |

### 5.2 Model
LightGBM `lambdarank`, **at most 120 trees**; the shipped model uses up to 15 leaves and depth 5, because the judged set is small. These sizes also fit the CPU budget. Monotone constraints: `+` on `cite_pctl_age`, `title_coverage`, `lex_present` where present. Early stopping on dev nDCG@10; the variant is chosen on dev, averaged over popularity levels.

### 5.3 In-Worker inference
The model is flattened into typed arrays (`Int16Array feature`, `Float32Array threshold`, `Int32Array left/right`, `Float32Array leaf`), stored in `model/ltr.bin` and loaded once per isolate. Cost: 150 docs × 120 trees × ~6 levels ≈ 108k node visits, about 0.5 ms. A parity test against Python LightGBM requires |Δ| < 1e-6.

## 6. Rerank call, blend, diversification
- **Diversification: not applied (ADR-029).** The cluster-based version (a document's IVF cluster is implied by its id range; repeated clusters in the top 20 penalised with λ = 0.85) cost 0.039 R@20 and 0.016 nDCG@10 on LitSearch, both significant after Holm correction ([results](results/litsearch-sample.md)). `diversify()` stays in `@rpde/search`, tested, for a future novelty-aware evaluation.
- **Rerank (step 2):** `POST /v1/search/rerank {rerank_token, items}`. The token is an HMAC (Worker secret) over the query, the first page's doc ids (at most 25) and ranker scores, `index_version` and a 2-minute expiry. The browser sends the titles and card snippets it already shows, because reading the cards in the Worker would not fit its CPU limit (ADR-033). A client that sends other texts only changes its own order. The model is `@cf/baai/bge-reranker-base` on **title + ~300-character snippet**.
- **Cost:** ≈ **0.9 neurons** per call (estimated from the rates measured in [spike 04](spikes/spike-04-workers-ai.md)); 1,200-character inputs cost ~2.8.
- **Latency:** measured p50 334 ms, max 704 ms for 1,200-char inputs. Because the first results are already on screen, the call gets a **600 ms timeout**; on timeout the page keeps the LTR order.
- `final = α·z(ce) + (1−α)·z(ltr)` with **α = 0.3**, chosen on judged-dev and confirmed on judged-test on the 1M index (nDCG@10 0.800 → 0.817, p = 0.0001; on the sample α = 0.4 gave LitSearch 0.464 → 0.471, not significant; ADR-039). The browser reorders the visible list with a short animation and marks it "refined".
- **Open:** 1,200 characters of text scored higher on LitSearch (0.504) but need an extra text store. Decided once the 1M index shows the download cost (ADR-039).

## 7. When to rerank
Every first page is reranked while the day's rerank bucket lasts (`rerankDecide` in `@rpde/search`); after that the page keeps the ranker's order.

The original plan was to skip "easy" queries by query performance prediction (engine overlap@10 and the LTR score gap). Measured, that rule skipped no query at all, and none of the signals predicted which queries gain, so it was removed (ADR-039).

## 8. Deep Search and Ask
Plan → search the question and 2–4 sub-queries → fuse → follow citations → grade 60 papers → at most one more round → a reason for each of the top 10. The full design is in [16](16-deep-search.md).

- **Models** ([spike 09](spikes/spike-09-deep-search-models.md)): `glm-4.7-flash` writes sub-queries and reasons, `clef-flash` grades.
- **Citation expansion is worth its place here** (row F, [results](results/litsearch-sample.md)): it reached 71 of the 220 LitSearch gold papers missing from the first 20, 26 of them not among the text engines' candidates at all. Placed right after the first 20, it lifts R@100 from 0.806 to 0.836 (Holm p = 0.028). It does not touch the first page, so it stays out of standard search.

## 9. CPU and I/O budget per search (measured in Phase 0, re-measured on Cloudflare in spike 08)
Spike 08 measured the full in-Worker search on Cloudflare at ~15–20 ms CPU p50 (receiving ~1.2 MB of index files ≈ 5 ms, lexical scoring ≈ 11 ms, both engines ≈ 15 ms; Cloudflare's machines ran the same code ~3× slower than the dev PC). Cutting the work to fit 10 ms lowered nDCG@10 from 0.442 to 0.404 and still did not fit. So retrieval moved to the browser (ADR-031), and the Worker's search work is split into two small requests.

**Retrieval budgets** (`@rpde/search` `retrieve()`; the same code runs in the browser, the Worker and the evaluation):
| Budget | Used by | Terms | Lexical top | Work units | Tails | Dense top | Reads | Dense bytes |
|---|---|---|---|---|---|---|---|---|
| `BROWSER_BUDGET` | web app, evaluation row C0 | 12 | 300 | 200,000 | 2 | 100 | 36 | 1,500 KB, ≤ 24 clusters |
| `BROWSER_FILTERED_BUDGET` | web app, when a filter is set (over-fetch, so filters still leave a full page) | 12 | 1,000 | 200,000 | 2 | 400 | 36 | 1,500 KB, ≤ 24 clusters |
| `SERVER_BUDGET` | `GET /v1/search` (API clients, browser fallback) | 6 | 300 | 20,000 | 0 | 100 | 12 | 400 KB |

The browser budget is exactly the configuration evaluated on LitSearch (row C0), so moving retrieval did not change result quality: the evaluation runner calls the same `retrieve()` with `BROWSER_BUDGET` and its rankings are identical. `SERVER_BUDGET` is smaller because `GET /v1/search` still runs under the 10 ms limit; its cost is measured and reported, not gated.

**Worker CPU per search (rule of ADR-055: median ≤ 5 ms, p90 ≤ 9 ms, none stopped, not slower than the live version):**
| Request | Work | I/O |
|---|---|---|
| `GET /v1/search/embed` | parse, BudgetDO reserve, cache lookup, base64 encode | 1 AI call or 1 D1 read, 1 DO call |
| `POST /v1/search/rank` | validate ≤ 32 KB body, feature-store lookups (hot set), delta, RRF, sort, facets, JSON | the feature file on a cold isolate (§2.3 of 04), 1 D1 batch |

Measured results are in [results/cloudflare-exit-check.md](results/cloudflare-exit-check.md).

**In the browser:** retrieval reads ~0.7 MB (lexical) + ~0.5 MB (dense) on a cold cache, and nothing for files already cached. Scoring takes a few ms on a laptop and tens of ms on a mid-range phone.

**Step 2, `POST /v1/search/rerank` (only when QPP says so):** verify token, ≤ 25 card reads, inflate 25 records, 1 AI call, blend: **≤ 6 ms CPU, ≤ 27 subrequests** (target; Phase 3). Spike 08 measured reads at ~3.5–4 ms per MB, so ~2 MB of card blocks would not fit. If the measured cost is over budget, the browser, which already holds the cards it displays, sends the top-25 titles and snippets in the request body, and the token binds their hash.

**Latency:** uncached edge reads cost ~300–600 ms per wave, cached ones ~5–10 ms (spike 02), and files already in the browser's HTTP cache cost nothing. The query embedding runs in parallel with lexical retrieval, so a search is bounded by the slower of the two, plus the `/rank` round trip. ADR-031 gate, measured in a real browser with 4G throttling (`apps/web/e2e/live.spec.ts`): first search in a fresh browser ≤ 1.5 s median, repeat search ≤ 400 ms median, and no frame with over 50 ms of script on a 4× slowed CPU (Long Animation Frames; rendering time is reported separately). Measured: 1.04 s, 182–190 ms and 29–35 ms ([results/split-search-live.md](results/split-search-live.md)). NFR-2 (p95 ≤ 600 ms) is measured on warm caches, and cold-cache latency is reported separately. A warm-up script (`tools/warm`) fetches the hot files before demos and evaluation runs; static-asset requests are free.

A **work-unit governor** (postings decoded + vectors scanned + tree nodes visited + bytes read) stops expansion when a configurable limit is reached. Work units are deterministic, so CI can assert them, unlike wall-clock CPU time.

## 10. Neuron budget (10,000/day, enforced by BudgetDO)
| Bucket | Cap/day | Rate basis (verify) | Buys |
|---|---|---|---|
| `embed_delta` | 900 | Qwen3-Embedding-0.6B 1,075 / M tokens, 215 tokens/paper ≈ 0.23/paper (measured, spike 05b) | ~3.9k new papers |
| `embed_query` | 400 | 0.031/query for short queries, 0.047 for LitSearch-length questions (measured; the instruction adds ~23 tokens) | ~8.5k–13k uncached queries; beyond that dense is skipped (`degraded:["dense"]`) |
| `rerank` | 2,800 | ≈ 0.9/rerank, top-25 title + snippet (from measured rates) | ~3,000 reranked searches |
| `deep` | 5,500 | clef-flash 3,455 / M in; glm-4.7-flash 5,500 / M in, 36,400 / M out | 26–47 runs ([16](16-deep-search.md) §5) |
| `reserve` | 400 | — | retries, spikes |

Rates measured in [spike 04](spikes/spike-04-workers-ai.md); every Workers AI response reports its exact `neurons`, which BudgetDO uses to reconcile. Query embeddings are cached so repeated queries cost 0 neurons: first in an isolate LRU (512 entries), then in the D1 table `query_embed_cache` (f16 vectors, 2-day TTL; one row read per lookup, one row written per miss), keyed by a hash of model + query instruction + normalised query (ADR-028; the Cache API does not work on `*.workers.dev`). Each bucket supports reserve → reconcile. Borrowing fixes the degradation order:
- when `embed_query` is spent, a query embedding is charged to today's unspent `rerank` (dense retrieval is worth more than a rerank, so the rerank is what goes first);
- after 18:00 UTC, unused `reserve` can be borrowed by `rerank`;
- `embed_delta` neither lends nor borrows, so new papers are always embedded.

The rank step issues a rerank token only while at least one rerank's worth (1 neuron) is left, read from a 30 s per-isolate cache of the budget. A synthetic busy day (40,000 searches, 1,500 new papers, 20 Deep runs; `apps/worker/test/budget-sim.test.ts`) ends with every bucket under its cap, rerank refused from 10:58 UTC and query embeddings only from 22:04 UTC, all new papers embedded, 7 tokens issued that the budget then refused (against 3,559 reranks), and the recorded spend equal to the reported neurons.

## 11. Recommendations, feeds, alerts
- **Similar papers:** from the graph-block SIM section (static, served to the browser).
- **Library suggestions** (ADR-057): the similar-paper lists of the 20 papers saved last are added up in the browser, without saved and retracted papers; the 12 best are shown with the saved paper they come from. No AI and no Worker request.
- **Alerts as RSS/Atom:** `/v1/feeds/{feed_token}.xml` runs the saved search restricted to the **delta + last version's new docs**, and is cacheable for 6 h.

## 12. Explainability
`?explain=1` returns per result: `lex_rank, dense_rank, delta_rank, rrf, ltr, ce, final` plus the top-5 feature contributions (path-attribution approximation). The UI shows a "Why this result?" panel.
