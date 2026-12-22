# Spike 02: Static assets as the index store

- **Date:** 2026-12-22 · **Status:** Done (remote, Workers Free). Storage works; **the read path needs a redesign** (ADR-025, proposed).
- **Question:** Can Workers Static Assets hold the ~1.9 GB index, and can the Worker read it fast and cheaply enough during a search?
- **Code:** [`tools/spike-assets/`](../../tools/spike-assets/): `gen.mjs` builds a dummy index with the exact v1 layout from [04](../04-storage-and-index-format.md) §2 (random bytes, so nothing compresses); the throwaway Worker `rpde-spike-assets` reads it through the `ASSETS` binding; `probe.mjs` drives it. CPU and wall times come from `wrangler tail` (Cloudflare's own `cpuTime`/`wallTime` per request).

## Storage
| Check | Result |
|---|---|
| Deploy 15,431 files, 1.88 GiB (v1 layout) on Workers Free | ✅ accepted, no total-size limit hit |
| Upload time (home connection) | 562 s (~3.4 MB/s) |
| Redeploy with unchanged assets | 37 s (content-hashed, nothing re-uploaded) |

## Read path
| Check | Result |
|---|---|
| Subrequest ceiling per invocation | **50**. The 51st `ASSETS.fetch` fails with "Too many subrequests". The design assumed ~1,000. |
| `Range` header on `ASSETS.fetch` | **Ignored**: 200 with the full file. Every read costs the whole file. |
| Search-shaped pattern (44 reads in 3 dependent waves, ~12 MB) | wall **p50 1,392 ms, p90 1,781 ms** (30 runs, random files) |
| Same, per wave | p50 321 / 566 / 467 ms |
| Uncached single read | ~200–500 ms (384 KB doc block up to 781 ms) |
| Repeat read inside one invocation | ~0 ms |
| Repeat reads across invocations | slow for the first minute, then **4–11 ms** once warm (cache is per server, so it takes several reads to warm) |
| **Worker CPU for the search pattern** (Cloudflare `cpuTime`) | **p50 24 ms, max 35 ms**: not killed, but 2–3× the 10 ms Free limit |
| CPU for 45 reads of 20 KB files | 7 ms |

## Findings
1. ✅ **Storage is fine:** 1.9 GB and 15.4k files deploy on Free without complaint, and redeploys with unchanged files are quick.
2. ❌ **Bytes cost CPU.** Receiving the data costs roughly 1.5–2 ms of CPU per MB plus ~0.15 ms per read. Spike 01 measured only the computation, so the v1 layout's ~12 MB per search is far over budget. Range reads would have helped, but the binding ignores `Range`.
3. ❌ **The 50-subrequest cap is real** and covers asset reads. The budget in [03](../03-architecture.md) §3 ("≤ 60 asset reads") is wrong. Whether D1, AI and DO binding calls also count must be checked in Phase 1; plan as if they do.
4. ⚠️ **Cold reads are slow.** Each dependent wave of uncached reads costs ~300–600 ms, so three waves miss the 600 ms p95 target (NFR-2). Warm reads are fast (~5–10 ms), so latency depends on traffic keeping files cached.
5. 📌 The Free plan did not terminate requests at 24–35 ms CPU. That is leniency, not a guarantee, and must not be designed in.

## Proposed redesign (ADR-025, needs agreement)
Goal: **≤ 1.5 MB and ≤ 30 asset reads per search in the Worker, in at most 2 dependent waves**, and move everything only the browser needs to the browser.
1. **Hold small hot structures in isolate memory:** dictionary root, projection, centroids, LTR model and the column chunks (~18 MB together), loaded once per isolate. This removes the first wave entirely.
2. **Hash-partitioned postings packs with their own term directory:** a term hashes straight to one pack, so the separate dictionary wave disappears. Packs shrink to ~64 KB, and long lists are capped at an impact-ordered prefix of ≤ 128 KB, so a search reads ~9 small packs instead of 9 packs plus 2 × 1.8 MB.
3. **Split cluster files:** binary codes (~31 KB per cluster) are separate from the int8 rescoring vectors, and `nprobe` drops to 8–10.
4. **The browser reads result-card and paper-page data** (doc store, graph and columns for display) directly from static assets. Those requests are free and unlimited, cost no Worker CPU or subrequests, and the browser's HTTP cache keeps them.
5. **Latency:** NFR-2 (600 ms p95) applies to warm caches; cold searches are reported separately. A warm-up script fetches the hot files before demos and evaluation runs. Static-asset requests are free.
6. **File budget:** smaller packs raise the file count (~5.5k packs + 4,096 split cluster files). This must be re-balanced against the 19k guard in Phase 1, possibly by merging small entity and suggest files.

Phase 1 builds the real format to this budget and re-runs this harness with real files as an exit criterion.
