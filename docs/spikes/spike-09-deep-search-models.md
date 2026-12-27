# Spike 09: Workers AI models for Deep Search

- **Date:** 2026-12-26 · **Status:** Done. Changes the design: [16](../16-deep-search.md), ADR-043.
- **Question:** Which models on the free plan can write sub-searches and grade papers, at what cost and speed?
- **Code:** [`pipeline/spikes/spike09_deep_judge.py`](../../pipeline/spikes/spike09_deep_judge.py). Spent: about 3,200 neurons of one day's free 10,000 (estimated from token counts for Clef and bge).

## The planned models are gone
`@cf/meta/llama-3.2-3b-instruct` (the old default) and `@cf/qwen/qwen3-30b-a3b-fp8` answer `5028: … was deprecated on 2026-11-20`, although the pricing page still lists both on 2026-12-26. **A price or a documentation page does not prove that a model answers.** On the same day there was no retirement notice for the site's embedder or reranker.

## Writing searches and reasons (one question, ten papers)
| Model | Plan: neurons, time | Grade 10 papers: neurons, time | Notes |
|---|---|---|---|
| glm-4.7-flash | 2.0, 1.4 s | 21.8, 2.6 s | Valid JSON; gave the paper that needs *paired* data a 0, as it should (gpt-oss: 1) |
| llama-3.1-8b-instruct-fp8-fast | 2.1, 1.3 s | 21.9, 1.7 s | Valid JSON; sub-searches repeat the question's words |
| gemma-4-26b-a4b-it | 2.1, 2.4 s | 27.6, 7.9 s | Valid JSON. Thinking must be switched off, or it uses up the output limit and returns nothing |
| gpt-oss-20b | 4.2, 0.6 s | 48.5, 1.6 s | Always thinks a little; twice the price |
| granite-4.0-h-micro | 0.6, 3.7 s | 6.6, 9.8 s | Cheapest; gave an unrelated diffusion paper the top grade |

One question is an impression, not a measurement. Grading was therefore measured.

## Grading, against expert grades
450 TREC-COVID pairs (NIST assessors, stratified by grade). AUC: how often a relevant paper scores above a less relevant one. κ: quadratic-weighted, after rounding to the experts' scale.

| Grader | κ | AUC any relevance | AUC top grade | Neurons/paper | Time per call p50 / p95 |
|---|---|---|---|---|---|
| **clef-flash, 10 per call** | 0.432 | **0.847** | **0.794** | 1.5 | 0.37 s / 0.67 s |
| clef-flash, 1 per call | 0.442 | 0.857 | 0.808 | 1.7 | 0.22 s / 0.44 s |
| glm-4.7-flash, 10 per call | **0.518** | 0.774 | 0.757 | 2.6 | 2.4 s / 14.4 s |
| bge-reranker-base, 10 per call | 0.316 | 0.704 | 0.679 | not measured | 0.34 s / 0.65 s |
| Qwen3-8B on the local GPU (ADR-035 judge) | 0.469 | 0.770 | 0.748 | local | n/a |

On half of the CSFCube pairs (267, computer science, a whole abstract as the query) clef-flash reached κ 0.477, AUC 0.867 and 0.843. Qwen3-8B on all 534: κ 0.525, AUC 0.761 and 0.801.

**Reading it:** Clef-Flash orders papers best, and is fast. GLM agrees best on the grade itself. Part of Clef's AUC lead comes from its continuous scores: whole grades produce ties, which count half. Grading ten papers in one call costs little accuracy and keeps a run under the free plan's 50 calls per request.

## Consequences
1. Clef-Flash grades; GLM-4.7-Flash writes sub-searches, reasons and answers.
2. Its rounded grade runs below its ordering ability, so "enough good papers" is decided on its score with a threshold set on judged development queries.
3. Clef-Flash orders these pairs better than the site's reranker. It costs about ten times as much for 25 papers, so it cannot replace it for every search. It may be a better *labeller* for ranker training than Qwen3-8B; not tested.
