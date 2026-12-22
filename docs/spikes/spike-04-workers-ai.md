# Spike 04: Workers AI neuron cost and latency

- **Date:** 2026-12-22 · **Status:** Done (remote, Workers Free). Budgets in [06](../06-search-ranking.md) §10 corrected.
- **Question:** What do the embedder and the reranker really cost in neurons and latency, and does the 10k neurons/day budget hold?
- **Code:** [`tools/spike-ai/`](../../tools/spike-ai/) (throwaway Worker `rpde-spike-ai` plus `probe.mjs` and `latency.mjs`). Test text: 1,000 recent arXiv cs.IR/cs.CL/cs.DB titles and abstracts (median 1,543 characters).
- **Method:** every Workers AI response reports its own cost (`meta.neurons` or `usage.neurons`) and token count, so the figures below are exact, not estimates. Latency is measured inside the Worker around `env.AI.run`.

## Cost
| Call | Tokens | Neurons | Rate |
|---|---|---|---|
| bge-m3, 16 abstracts | 8,288 (518/paper) | 8.91 (**0.56/paper**) | 1,075 / M tokens |
| bge-m3, search query (12 samples) | ~10–17 | **0.018/query** | same |
| qwen3-embedding-0.6b, same 16 abstracts | 4,717 (295/paper) | 5.07 (0.32/paper) | 1,075 / M tokens |
| qwen3-embedding-0.6b, search query | ~7–13 | 0.014/query | same |
| embeddinggemma-300m | not reported | not reported | n/a |
| bge-reranker-base, top-25 × 1,200 chars | ~9,900 | **2.8/rerank** | 283 / M tokens |
| bge-reranker-base, top-50 × 1,200 chars | 17,200 | 4.86 | 283 / M tokens |

## Latency (inside the Worker, 12 runs)
| Call | p50 | max |
|---|---|---|
| bge-m3 query embedding | 153 ms | 577 ms |
| qwen3-0.6b query embedding | 158 ms | 402 ms |
| bge-reranker-base, top-25 | 334 ms | 704 ms |

## Findings
1. ⚠️ **Papers cost almost twice what the docs assumed.** Real arXiv abstracts are 518 bge-m3 tokens, not ~300. The daily intake of ~1.5k papers costs ~850 neurons, not ~450. **Fix:** `embed_delta` raised to 900.
2. ❌ **The query-embedding budget was wrong by ~40×.** 150 neurons buys ~8k queries, not "~6M query tokens". **Fix:** `embed_query` raised to 400 (~22k uncached queries/day), a query-embedding cache, and dense search degrades to lexical-only when the bucket is empty.
3. ✅ **Rerank cost matches the design** (2.8 neurons for the top 25), so ~1,000 reranked searches/day fit in the 2,800 bucket.
4. ⚠️ **Rerank latency threatens the 600 ms p95 target** (p50 334 ms, max 704 ms). **Fix:** a 250 ms timeout with fallback to the LTR order (`degraded:["rerank"]`), and the query embedding starts in parallel with the first lexical wave.
5. 📌 **Input to the model bake-off (ADR-009):** qwen3-embedding-0.6b has the same rate as bge-m3 but its tokenizer uses 43% fewer tokens on the same abstracts, so it is ~43% cheaper per paper. embeddinggemma does not report neurons, so its cost can't be metered per call; that counts against it, since BudgetDO reconciles from these fields.
6. 📌 **For spike 05:** Workers AI bge-m3 reports `pooling: "cls"`. The local GPU run must use CLS pooling and the same normalisation, or parity will fail.
7. Bulk fallback (drip-embedding 1M papers on Workers AI) would cost ~560k neurons, about 56 days of the entire free quota. This confirms ADR-023: embed the bootstrap corpus on the local GPU.

## New daily budget (10,000 neurons)
`embed_delta` 900 · `embed_query` 400 · `rerank` 2,800 · `deep` 5,500 · `reserve` 400.

Spike cost: about 60 neurons in total.
