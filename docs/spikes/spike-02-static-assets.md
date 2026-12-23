# Spike 02: Static assets as the index store

- **Date:** 2026-12-22, follow-up 2026-12-23 · **Status:** Done (remote, Workers Free). Storage works; the v1 read path failed; the v2 read path passes (**ADR-025, accepted**).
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

## Spike 02b: the v2 read path (2026-12-23)
- **Method:** `gen-v2.mjs` builds dummy files with the v2 sizes (600 × 64 KB hashed packs, 600 × 62 KB cluster files, 100 × 128 KB tails, hot set: 0.5 + 1 + 0.6 MB + 16 × 512 KB feature chunks; 1,320 files, 96 MiB). `probe-v2.mjs` drives the new routes; CPU comes from Cloudflare's `cpuTime` via `wrangler tail`.

| Pattern | Reads / bytes | Cloudflare CPU | Worker wall (uncached files) |
|---|---|---|---|
| Empty invocation (baseline) | 0 | 0–1 ms | — |
| Wave A only (9 packs + 8 clusters) | 17 / ~1.07 MB | p50 3 ms | p50 386 ms, p90 477 ms |
| **Waves A + B (+ 2 tails)** | 19 / ~1.33 MB | **p50 4 ms, max 5 ms** | p50 686 ms; 563 ms on a second pass |
| Cold isolate: hot set with 4 feature chunks + A + B | 25 / ~5.4 MB | p50 9 ms, max 10 ms | p50 920 ms |
| Cold isolate: hot set with all 16 feature chunks + A + B | 37 / ~11.5 MB | p50 22 ms, max 27 ms | p50 636 ms |

### Findings
1. ✅ **The v2 read path fits.** Reading costs 4–5 ms CPU instead of 24 ms. With ~3 ms of compute (spike 01) the warm total is ~7–8 ms, under the 9 ms target.
2. ✅ **Cold isolates fit if the hot set loads in stages.** Loading everything at once costs 22–27 ms; capping each request at a few chunks keeps it near 9–10 ms. Rule in [04](../04-storage-and-index-format.md) §2.3.
3. ⚠️ **Uncached latency is still one wave of ~400 ms.** Most searches need only wave A, so cold-cache p50 is ~400–700 ms. The warm-cache target (NFR-2) is met; cold latency is reported separately and a warm-up script is used before demos.

The design is written into [04](../04-storage-and-index-format.md) §2, §5–§8, [06](../06-search-ranking.md) §1, §3, §6, §9, [03](../03-architecture.md) §6–§7 and [07](../07-api-spec.md) §2.
