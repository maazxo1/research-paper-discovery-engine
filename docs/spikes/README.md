# Phase 0 spikes

Each spike tests one assumption from [10-roadmap.md](../10-roadmap.md) Phase 0. Any assumption that fails gets an ADR in [11-decision-log.md](../11-decision-log.md).

| # | Assumption | Status | Report | Blocked on |
|---|---|---|---|---|
| 1 | Search path ≤ 9 ms CPU p99 | ✅ Local pass (p99 6.1–6.7 ms). Led to ADR-021. | [spike-01-cpu.md](spike-01-cpu.md) | Production `cpuTime` check (Worker now deployed; needs the real search path) |
| 2 | Static-asset limits, `ASSETS` reads, edge caching | ⏳ Not started | n/a | Ready to run (logged in) |
| 3 | D1 FTS5 on free (delta segment) | ✅ Pass (local + remote). Found an FTS column bug and a read-budget problem, both fixed: ADR-022. | [spike-03-d1-fts5.md](spike-03-d1-fts5.md) | n/a |
| 4 | Workers AI neuron cost (embedder, reranker) | ⏳ Not started | n/a | Ready to run (logged in) |
| 5 | Local GPU ↔ Workers AI embedding parity (cos ≥ 0.99) | ⏳ Not started | n/a | Spike 4 (ADR-023: no Kaggle) |
| 6 | OpenAlex S3 Parquet scan on free compute | ⏳ Not started | n/a | Ready to run (uv + Python 3.12 installed) |
| 7 | DO alarms + WebSocket hibernation on free | ⏳ Not started | n/a | Ready to run (logged in) |

## Environment
- Cloudflare account: free plan, no payment method. Worker `rpde` on workers.dev, D1 `rpde-db` (EEUR). Wrangler login uses a limited OAuth scope set (no billing, DNS or KV scopes).
