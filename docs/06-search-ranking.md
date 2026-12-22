# 06 — Search, Retrieval and Ranking

## 1. The cascade

```mermaid
flowchart LR
  Q[query] --> P[Parse + classify]
  P --> N[Navigational: idmap / exact title]
  P --> L[Lexical: impact-ordered BM25F\ntop 300]
  P --> D[Dense: IVF + binary + int8\ntop 100]
  P --> X[Delta: D1 FTS5 + vector scan\ntop 50 + 50]
  N & L & D & X --> F[Weighted RRF → 150]
  F --> G[Citation expansion\nstandard + deep]
  G --> R[GBDT LTR → 30]
  R --> C{QPP: rerank useful\nand budget left?}
  C -- yes --> CE[Cross-encoder → blend]
  C -- no --> M
  CE --> M[MMR diversify → 20]
```

| Mode | Stages | Server CPU target | Neurons/search |
|---|---|---|---|
| `quick` | parse → lexical + dense + delta → RRF → LTR | ≤ 6 ms | ~0.02 |
| `standard` (default) | + citation expansion + adaptive cross-encoder | ≤ 8 ms | ~2.8 when reranked |
| `deep` / `ask` | DeepSearchDO state machine (§8) | per-step ≤ 8 ms | ~600–800 per run (shared budget) or BYOK |

## 2. Query understanding

### 2.1 Fielded syntax (`@rpde/query-parser`)
```
query   := clause+
clause  := ['-'] (field ':' value | '"' phrase '"' | term)
field   := author | title | abstract | venue | topic | year | doi | arxiv | oa | type | cites | citedby
year    := YYYY | YYYY '..' YYYY | '>' YYYY | '<' YYYY
```
The parser produces an **AST** and then a **plan**:
- `lexTerms`: tokens via `@rpde/tokenizer`, including bigrams and `a:` / `v:` fielded terms. Negations become exclusion sets.
- `filters`: a predicate over columns (year, field, subfield, flags), evaluated on columnar chunks.
- `graphFilters`: `cites:X` / `citedby:X`, resolved through graph blocks.
- `denseText`: the free text without operators.
- `deltaFts`: a safe FTS5 expression compiled from the AST (quoted tokens only). Raw user input never reaches FTS5.

Property-based tests (fast-check) guarantee that the parser never throws, that the compiled FTS5 string is always well-formed, and that `parse(print(ast)) == ast`.

### 2.2 Classification (deterministic rules, no LLM on the hot path)
| Class | Detector | Effect |
|---|---|---|
| Navigational | DOI / arXiv / OpenAlex ID regex, or ≥ 8 tokens that exactly match a title (bigram-heavy) | ID map lookup → rank 1 |
| Keyword | ≤ 4 content tokens, acronyms, quotes | RRF weights lexical 1.0 / dense 0.6 |
| Natural-language question | ≥ 6 tokens or interrogative / "how", "methods for" | lexical 0.5 / dense 1.0 |
| Author/venue-centric | `a:`/`v:` hits from the suggest data | Convert to filters + boost |

LLM query rewriting is used **only in Deep/Ask** (neuron budget).

## 3. Candidate generation

### 3.1 Lexical (base index)
Score-at-a-time over impact-ordered postings ([04](04-storage-and-index-format.md) §7.6), with a work-unit budget of 200k postings and top 300 returned. IDF is **global**, because there is one index (no shard-local statistics).

### 3.2 Dense (base index)
Query embedding (Workers AI, budget bucket `embed_query`) → projection → `nprobe` (default 14) centroids → Hamming top-400 → int8 rescoring → top 100 ([04](04-storage-and-index-format.md) §8).
- **Filters:** applied *after* rescoring via column predicates. If fewer than 40 survive, increase `nprobe` to 32 once. If still too few, return what we have with `partial:true`.
- **Fallback:** embed budget exhausted or AI error → skip with `degraded:["dense"]`.

### 3.3 Delta segment (D1)
One D1 round trip using `db.batch`:
1. `SELECT rowid, bm25(delta_fts, 3.0, 1.0, 0.5) FROM delta_fts WHERE delta_fts MATCH ?1 ORDER BY 2 LIMIT 50`
2. `SELECT ids, bins FROM delta_vec_pack` (1–2 rows: packed binary codes, rebuilt by the daily cron). The Hamming scan happens in the Worker (~0.3 ms), and the top 50 get int8 rescoring from a follow-up `SELECT id, vec_i8 FROM delta_papers WHERE id IN (…)` (50 rows).

**Read budget (ADR-022).** D1 Free allows 5M rows read/day, and D1 counts every row a query touches. Target: **≤ 60 rows read per search on average** (60k searches ≈ 3.6M). Measured in [spike 03](spikes/spike-03-d1-fts5.md): an FTS5 MATCH reads about 2 rows per matching paper. Controls:
- **Match guard:** before step 1, estimate delta matches as `df_base(term) / N_base × N_delta` using the base index statistics (free, already loaded). If the estimate exceeds 150, skip delta lexical for that query (`degraded:["delta_lexical"]`) and rely on delta dense.
- **Edge cache:** the delta result for (normalised query, filters, delta version) is cached with the Cache API for 10 minutes. Cache hits read 0 rows.
- **Metering:** `meta.rows_read` from every D1 result is logged and summed per day; an alert fires at 70% of the budget.

Delta BM25 scores are on a different scale from base impacts, so **only ranks** enter RRF.

### 3.4 Navigational
DOI/arXiv/OpenAlex → ID map. A hit is pinned at rank 1, and normal ranking follows.

### 3.5 Fusion: weighted RRF
`score(d) = Σ_r w_r / (k + rank_r(d))`, with k = 60 and per-class weights from `ranker-config.json` (bundled with the Worker, versioned). Ranks per list are kept as LTR features. Output: top 150.

### 3.6 Citation-seeded expansion (standard + deep)
Seeds = top 10 after RRF. Fetch their graph blocks (OUT + IN). Papers reached from ≥ 2 seeds and not already present are added (≤ 40), with feature `graph_hits`. Graph blocks are shared with the browser cache paths, so they are often already warm.

## 4. Features (assembled from columns, ~30)
| Group | Features |
|---|---|
| Lexical | `lex_rank`, `lex_score_norm`, `lex_present`, `title_coverage`, `title_phrase`, `query_idf_max`, `acronym_match` |
| Dense | `dense_rank`, `dense_cos`, `dense_present` |
| Delta | `delta_rank`, `is_delta` |
| Fusion | `rrf`, `n_lists` |
| Graph/impact | `cites_log`, `velocity`, `citerank_p`, `pagerank_p`, `cite_pctl_age`, `graph_hits` |
| Time | `age_years`, `is_recent_12m`, `year_hint_match` |
| Venue/type/flags | `venue_prior`, `is_oa`, `is_preprint`, `survey_title × intent_survey`, `retracted` |
| Quality | `has_abstract` |

`title_coverage` and `title_phrase` need titles: they come from the doc blocks of the top 150, deduplicated by block, and topic-clustered ID order keeps that to a small number of block fetches. If CPU or I/O is tight, those two features are computed only for the top 60 (the feature is NaN otherwise, and the GBDT handles missing values natively).

A **single feature spec** (`packages/ranking/features.json`) drives both the offline training extractor (Python reads the same JSON) and the Worker. A parity test checks identical vectors on 200 fixtures.

## 5. Learning-to-Rank
### 5.1 Labels
| Source | Construction | Notes |
|---|---|---|
| Citation-context queries | Citing sentence → cited paper (label 3), co-cited in the same paragraph (label 1) | Bulk, split by *citing* paper |
| UMBRELA-style LLM judgements | Pooled top-30 from several systems, graded 0–3 by an open LLM on the **local GPU** (4-bit 7–8B model) | Human audit of 300 pairs (Cohen's κ) |
| Click model (post-launch) | EventDO aggregates → position-bias-corrected labels (IPS, propensities from swap interventions) | Weekly |

### 5.2 Model
LightGBM `lambdarank`, **120 trees, max depth 6, 31 leaves**. These sizes are chosen for the CPU budget. Monotone constraints: `+` on `cite_pctl_age`, `title_coverage`, `lex_present`. Group-k-fold by query, early stopping on nDCG@10.

### 5.3 In-Worker inference
The model is flattened into typed arrays (`Int16Array feature`, `Float32Array threshold`, `Int32Array left/right`, `Float32Array leaf`), stored in `model/ltr.bin` and loaded once per isolate. Cost: 150 docs × 120 trees × ~6 levels ≈ 108k node visits, about 0.5 ms. A parity test against Python LightGBM requires |Δ| < 1e-6.

## 6. Cross-encoder, blend, diversification
- `@cf/baai/bge-reranker-base` on the **top 20–30** (title + first 1,200 chars of the abstract). Cost ≈ 283 neurons/M tokens; **measured 2.8 neurons for top-25** ([spike 04](spikes/spike-04-workers-ai.md)).
- **Latency guard:** measured p50 334 ms, max 704 ms. The call runs with a **250 ms timeout** (`AbortSignal.timeout`); on timeout the LTR order is returned with `degraded:["rerank"]`, so the 600 ms p95 target (NFR-2) holds. The query embedding (~155 ms p50) starts in parallel with the first lexical asset wave.
- `final = α·z(ce) + (1−α)·z(ltr)`, with α tuned on dev (start at 0.5).
- **MMR** over int8 vectors (λ = 0.85) on the top 20. Cluster members (duplicates) are collapsed.

## 7. Adaptive cascade (query performance prediction)
Rerank only when it is likely to help **and** budget remains:
- Pre-retrieval: `query_idf_max`, length, class.
- Post-retrieval: overlap@10 between the lexical and dense lists, LTR score gap between rank 1 and rank 10.
- Rule v1: skip rerank if overlap@10 ≥ 0.6 and the gap is large (an easy query). Always rerank NL questions while the budget is above 30%.
- v2: a logistic model trained offline to predict ΔnDCG from reranking. Evaluated as "quality at fixed neuron budget" ([08](08-evaluation-plan.md)).

## 8. Deep Search and Ask (DeepSearchDO)
| State | Work | Budget |
|---|---|---|
| Plan | LLM (JSON mode): 2–4 sub-queries, constraints, expected paper types | ~1.5k tokens |
| Retrieve | Standard cascade per sub-query (no CE) + **HyDE** (LLM writes a 100-word hypothetical abstract → embed → dense) | ~0.8k tokens per sub-query |
| Expand | Citation 1-hop from the top 15 | 0 neurons |
| Judge | LLM grades ≤ 60 candidates in batches of 10 → `{key, score 0–3, reason ≤ 20 words}` | ~12k tokens |
| Refine | If fewer than 8 score ≥ 2 and round < 2, write new sub-queries from the judged-relevant papers | — |
| Synthesize (ask) | Answer from the top-10 abstracts, every sentence citing `[n]` | ~4k tokens |
| Verify (ask) | Per (sentence, cited abstract): supported / partial / unsupported. Unsupported sentences are removed. | ~3k tokens |

- Default model: `@cf/meta/llama-3.2-3b-instruct` (cheap). `gpt-oss-20b` only if the budget allows. **BYOK** users choose their provider and model.
- Guards: Turnstile + login, ≤ 3 runs/user/day, a global bucket of ~5,500 neurons/day, and a per-run hard cap. Abstracts are wrapped as delimited data, never as instructions. Output schemas are fixed with Zod.
- Results are persisted to `deep_runs`. Judgements are kept, de-identified, for LTR training.

## 9. CPU and I/O budget per standard search (targets, verified in Phase 0)
| Step | CPU | I/O |
|---|---|---|
| Parse, classify, plan | 0.3 ms | — |
| BudgetDO reserve | 0.1 ms | 1 DO call |
| Lexical (≤ 200k postings) | 2.0–3.0 ms | 2–8 asset fetches |
| Dense (projection + 14 clusters + Hamming + rescore) | 1.5–2.5 ms | 1 AI call + 14 fetches |
| Delta | 0.3 ms | 1 D1 batch |
| RRF + features + LTR | 1.0 ms | ≤ 10 column/doc-block fetches |
| Rerank (I/O only) | 0.1 ms | 1 AI call |
| Snippets + JSON | 0.5 ms | — |
| **Total** | **~6–8 ms** | ~35–45 subrequests |

A **work-unit governor** (postings decoded + vectors scanned + tree nodes visited) stops expansion when a configurable limit is reached. Work units are deterministic, so CI can assert them, unlike wall-clock CPU time. If production `cpuTime` p99 exceeds 9 ms, the escape hatches in [03](03-architecture.md) apply: lower nprobe/work units, client-assisted lexical, or a split Worker.

## 10. Neuron budget (10,000/day, enforced by BudgetDO)
| Bucket | Cap/day | Rate basis (verify) | Buys |
|---|---|---|---|
| `embed_delta` | 900 | bge-m3 1,075 / M tokens, 518 tokens/paper ≈ 0.56/paper (measured) | ~1.6k new papers |
| `embed_query` | 400 | 0.018/query (measured) | ~22k uncached queries; beyond that dense is skipped (`degraded:["dense"]`) |
| `rerank` | 2,800 | 2.8/rerank, top-25 (measured) | ~1,000 reranked searches |
| `deep` | 5,500 | llama-3.2-3b ≈ 4.6k / M in; gpt-oss-20b ≈ 18k / M in, 27k / M out | ~20–30 runs (3B) or ~6–8 (20B) |
| `reserve` | 400 | — | retries, spikes |

Rates measured in [spike 04](spikes/spike-04-workers-ai.md); every Workers AI response reports its exact `neurons`, which BudgetDO uses to reconcile. Query embeddings are cached (Cache API, keyed by normalised query + model) so repeated queries cost 0. Each bucket supports reserve → reconcile. Unused `reserve` can be borrowed by `rerank` after 18:00 UTC.

## 11. Recommendations, feeds, alerts
- **Similar papers:** from the graph-block SIM section (static, served to the browser).
- **Library feed** (Worker): user vector = recency-weighted mean of the library papers' int8 vectors, read from cluster files via the `cluster` column. It probes the IVF, filters to the last 12 months, excludes papers already in the library, then applies LTR. No neurons needed.
- **Alerts as RSS/Atom:** `/v1/feeds/{feed_token}.xml` runs the saved search restricted to the **delta + last version's new docs**, and is cacheable for 6 h.

## 12. Explainability
`?explain=1` returns per result: `lex_rank, dense_rank, delta_rank, rrf, ltr, ce, final` plus the top-5 feature contributions (path-attribution approximation). The UI shows a "Why this result?" panel.
