# The first 1M index: build and checks

Index v5, 1,044,636 papers, built on 2026-12-26 with the learned ranker `ltr-10645f075df1` (trained on the sample). **Not deployed: the daily-check searches fail.**

| Check | Result | Needed |
|---|---|---|
| Vectors against Workers AI (1,000 papers) | mean 0.9999, min 0.9997 | ≥ 0.99, ≥ 0.97 |
| Vector index, papers as queries: 10@100 | 0.933 | ≥ 0.80 |
| Exact title finds the paper first | 99.5% | ≥ 95% |
| Surname + two topic words, top 10 | 85.0% (98.0% on the sample) | ≥ 80% |
| Daily-check searches that find their paper | **18 of 20** | ≥ 19 |
| Files, size | 15,879 files, 1.9 GB | < 19,000 files |

LitSearch is in [litsearch-full.md](litsearch-full.md). With the ranker, R@20 falls from 0.663 on the sample to 0.515, and nDCG@10 from 0.464 to 0.308. Even an exact vector search falls from 0.694 to 0.591, so part of this comes from having ten times more papers to choose from.

| Step | Time | Peak memory |
|---|---|---|
| Clusters, citation scores, similar papers, export | 20.5 min | 12.0 GB |
| Search files | 12.3 min | 1.8 GB |

## Where known papers get lost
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
