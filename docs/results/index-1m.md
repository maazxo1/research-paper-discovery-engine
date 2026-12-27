# The 1M index: build and checks

Index v5, 1,044,636 papers, built on 2026-12-26 with the ranker `ltr-475442c76468`, retrained on the 1M index (ADR-047), and up to 24 clusters per search in the browser (ADR-048). **Live since 2026-12-27 09:20** (version `2117bb44`), without the daily new papers (ADR-056). Earlier versions failed the CPU gate of the time and were rolled back (ADR-050, ADR-052). The daily-check searches find 18 of 20 papers, also on the live site; the target is 19, and the owner accepted 18.

| Live CPU, 27 December | embed p50 / p90 / p99 | rank p50 / p90 / p99 |
|---|---|---|
| 400 searches | 1 / 1 / 4 ms | 3 / 4 / 8 ms |
| 600 searches | 0 / 1 / 2 ms | 2 / 4 / 5 ms |

No request failed or was stopped in either run. Cloudflare reported 95 and 102 of the rank requests ([all runs](index-1m-live-cpu.json), [experiments](cpu-experiments.json)).

| Check | First build | This build | Needed |
|---|---|---|---|
| Vectors against Workers AI (1,000 papers) | mean 0.9999, min 0.9997 | same vectors | ≥ 0.99, ≥ 0.97 |
| Exact title finds the paper first | 99.5% | 99.5% | ≥ 95% |
| Surname + two topic words, top 10 | 85.0% | 88.0% | ≥ 80% |
| Exact top 10 kept by vector search, short searches | 81.6% | 88.8% | ≥ 88% |
| Known papers found in the top 10, new searches (438) | 74.0% | 78.1% | better, p < 0.05 |
| Topic quality on judged searches (nDCG@10, 112) | 0.783 | 0.800 | at most 0.01 lower |
| Reranking the first page (nDCG@10, 112) | not measured | 0.800 → 0.817 | better, p < 0.05 |
| Filters on a fresh Worker | wrong until enough searches | 0 wrong of 350 | 0 |
| First search on 4G, repeat search (local server) | not measured | 1.21 s, 0.24 s | ≤ 1.5 s, ≤ 0.4 s |
| **Daily-check searches that find their paper** | 18 of 20 | **18 of 20** | ≥ 19 |
| Files | 15,879 | 15,849 | < 19,000 |

LitSearch (reported, not a gate; [litsearch-full.md](litsearch-full.md)): R@20 0.515 → 0.546 and nDCG@10 0.308 → 0.354. The sample index scores 0.663 and 0.464. Even an exact vector search falls from 0.694 to 0.591, so part of the gap comes from having ten times more papers to choose from.

The two daily-check misses are "Hamilton inductive graphs" (GraphSAGE) and "federated averaging of model updates from mobile devices" (FedAvg).

| Step | Time | Peak memory |
|---|---|---|
| Clusters, citation scores, similar papers, export | 20.5 min | 12.0 GB |
| Search files | 12.3 min | 1.8 GB |

## Where known papers got lost in the first build
Position of the expected paper after each step ("-": not found):

| Search | Expected paper | Keywords | Vectors | Merged | Ranker |
|---|---|---|---|---|---|
| Vaswani attention | Attention Is All You Need | 17 | - | 17 | 15 |
| Hamilton inductive graphs | GraphSAGE | 96 | - | 122 | 105 |
| federated averaging of model updates from mobile devices | FedAvg | - | 35 | 45 | 70 |
| unpaired image translation | CycleGAN | 282 | 31 | 78 | 74 |

1. **Ranking.** Every one of these papers is retrieved, then placed too low. The ranker uses text features only, because citation features did not help on the sample. In a corpus ten times larger, many more papers match the words equally well, and nothing prefers the one the field cites.
2. **Vector search reads too small a share of the index.** For the 129 tuning queries, the served search keeps 81.6% of the exact top 10. It opens about 9 of 2,295 clusters, against 9 of 211 on the sample. The gate above uses papers as queries, which are easier than short searches, so it did not show this.

| Clusters opened | Exact top 10 kept | Download |
|---|---|---|
| 8 | 80.5% | 0.5 MB |
| 16 | 86.4% | 1.0 MB |
| 32 | 91.2% | 1.9 MB |
| 64 | 94.7% | 3.7 MB |
