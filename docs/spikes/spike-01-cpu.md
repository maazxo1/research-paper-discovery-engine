# Spike 01: Search hot path vs the 10 ms CPU limit

- **Date:** 2026-12-22 · **Status:** Done (local). Production confirmation pending (needs deploy).
- **Question:** Can a standard search (lexical + dense + fusion + LTR + snippets) run in ≤ 9 ms CPU p99 on Workers Free?
- **Code:** [`tools/bench/src/spike-cpu.ts`](../../tools/bench/src/spike-cpu.ts) (uses the real `@rpde/codecs` and `@rpde/ranking`). Run with `pnpm bench:cpu`.

## Setup
- Synthetic 1M-doc workload. Postings are impact-ordered segments with BP128 deltas ([04](../04-storage-and-index-format.md) §7.4). Doc IDs are uniformly random, which is pessimistic compared with topic-clustered IDs.
- Dense: 1024→256 projection, scan of 4,096 centroids, 14 clusters × 244 vectors, Hamming top-400, int8 rescoring top-100.
- LTR: 120 trees, depth 6, 150 docs × 30 features. RRF over 300 + 100 + 50.
- Snippets: 20 docs from about 4 doc blocks. Two variants: (a) gunzip whole 512-doc blocks, (b) per-record raw-deflate.
- Machine: AMD Ryzen 5 7500F, Node 22.18 (V8, the same engine as workerd). 200 iterations, first 10 excluded from the warm percentiles.

## Results (ms)
| Stage | typical p50 | typical p99 | worst p50 | worst p99 |
|---|---|---|---|---|
| lexical | 0.76 | 3.06 | 2.23 | 3.47 |
| dense | 1.21 | 2.24 | 1.21 | 2.24 |
| fusion (RRF) | 0.04 | 0.14 | 0.04 | 0.06 |
| LTR | 0.71 | 0.96 | 0.71 | 0.86 |
| snippets: whole-block gunzip ×4 | 5.92 | 7.80 | 5.86 | 7.48 |
| snippets: per-record inflate ×20 | 0.17 | 0.44 | 0.14 | 0.21 |
| **total (per-record variant)** | **2.91** | **6.07** | **4.34** | **6.73** |

Typical = 62k postings (9 terms incl. bigrams). Worst = 200k postings (10 pruned long lists). The cold first query took **20.6 ms** (JIT warm-up).

## Findings
1. ✅ **The warm hot path fits:** p99 ≈ 6.1–6.7 ms, leaving ~2–3 ms of headroom for parsing, D1 delta, features and JSON.
2. ❌ **Whole-block gzip doc store is not viable:** decompressing 4 blocks costs ~6–8 ms on its own. **Decision:** compress each record individually (raw deflate) behind an offset table. Size cost: +22% on synthetic text (304 KB vs 250 KB per 512 docs), likely less on real abstracts. → **ADR-021, spec [04](../04-storage-and-index-format.md) §5 updated.**
3. ⚠️ **Cold isolates:** the first query after isolate start ran ~20 ms (unoptimised code). Mitigations, in order:
   - (a) a **cold-isolate budget**: the work governor uses ~40% budgets for the first few requests an isolate serves (fewer postings, nprobe 6, LTR on the top 60)
   - (b) keep the per-request code path small and monomorphic
   - (c) measure the real production cold-start `cpuTime` before deciding more
4. **The dense stage is dominated by the 4,096-centroid scan** (~1M multiply-adds). Optimisation if needed: two-level IVF (64 coarse × 64 fine centroids → ~600 dot products), or int8 centroids.
5. **Hardware caveat:** a desktop Zen 4 core is probably faster than a Cloudflare edge core. Treat these numbers as optimistic by up to ~1.5–2× until confirmed in production.

## Follow-ups
- [ ] Deploy a `/v1/_spike/cpu` endpoint (flag-gated) and read `cpuTime` from Workers Logs for cold and warm requests (needs a Cloudflare login).
- [ ] Implement the cold-isolate budget in `WorkGovernor` (Phase 2).
- [ ] Re-run with topic-clustered doc IDs and real abstracts (Phase 1 sample index).
