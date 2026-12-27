# Reranker parity: local GPU vs Workers AI

Run 2026-12-24 (`rpde_pipeline.eval.rerank_parity`, raw numbers in `rerank-parity.json`).

**Question.** Do the open weights `BAAI/bge-reranker-base` on the local GPU score like
Workers AI's `@cf/baai/bge-reranker-base`? If they do, the offline evaluation rows that
rerank (G, G1, H) can run on the GPU at no neuron cost and still describe production.

**Inputs.** 8 CitCtx-dev queries × their RRF top 25 (200 pairs), each text exactly what the
browser sends to `/v1/search/rerank`: title + ". " + the abstract clipped to 320 characters
at a word boundary.

## Result: pass

| Check (every query) | Bound | Worst query |
|---|---|---|
| Largest score difference (sigmoid scale, 0–1) | ≤ 0.001 | 0.00092 |
| Pearson r | ≥ 0.999 | 0.99999 |
| Same top 5 (ties within 0.001 allowed) | 8 of 8 | 8 of 8 |
| Spearman ρ (reported, not a gate) | — | 0.908 (mean 0.988) |

The largest difference, 0.00092, is close to its bound. It occurs on a query whose top
scores are high, where the two runtimes' arithmetic differs most in absolute terms. At
Pearson r ≥ 0.99999 on every query it cannot reorder items that differ by a real margin,
but a future model or runtime change could cross the bound and should be rechecked.

## The rule was changed after a first failure

The first version passed only if Spearman ρ ≥ 0.99 on every query. One query failed with
ρ = 0.908 while its scores agreed to Pearson r = 0.999999 and a largest difference of
0.000024. That query, "2) SYNTHIA to Cityscapes", is a scrap of a citing sentence with no
relevant candidate: 2 candidates scored near 0.011 and the other 23 sat at the sigmoid
floor, 14 of them equal to six decimals (0.000037). Spearman ranks those near-ties, so
differences of about 1e-7 reordered the tail.

A rank statistic does not measure agreement between saturated scores, so the gate is now
on the score values themselves (the table above), and ρ is reported only. The values must
agree, not only their order, because the offline rows use the GPU scores in place of
Workers AI's. The change was made after seeing the failure; the test
`test_saturated_near_ties_do_not_fail_the_check` reproduces that query.

## Cost

200 reranker pairs on Workers AI, within the free daily allowance (the response reported
no neuron usage).
