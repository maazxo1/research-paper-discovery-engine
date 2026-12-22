# Phase 0 spikes

Each spike tests one assumption from [10-roadmap.md](../10-roadmap.md) Phase 0. Any assumption that fails gets an ADR in [11-decision-log.md](../11-decision-log.md).

| # | Assumption | Status | Report | Blocked on |
|---|---|---|---|---|
| 1 | Search path ≤ 9 ms CPU p99 | ✅ Local pass (p99 6.1–6.7 ms). Led to ADR-021. | [spike-01-cpu.md](spike-01-cpu.md) | Production `cpuTime` check (Worker now deployed; needs the real search path) |
| 2 | Static-asset limits, `ASSETS` reads, edge caching | ⚠️ Storage passes (1.88 GiB, 15.4k files). Read path fails: 50-subrequest cap, no Range, ~12 MB/search costs 24 ms CPU. Redesign proposed: ADR-025. | [spike-02-static-assets.md](spike-02-static-assets.md) | Decision on ADR-025 |
| 3 | D1 FTS5 on free (delta segment) | ✅ Pass (local + remote). Found an FTS column bug and a read-budget problem, both fixed: ADR-022. | [spike-03-d1-fts5.md](spike-03-d1-fts5.md) | n/a |
| 4 | Workers AI neuron cost (embedder, reranker) | ✅ Measured. Budgets corrected (query embeds were off ~40×); rerank needs a 250 ms timeout. | [spike-04-workers-ai.md](spike-04-workers-ai.md) | n/a |
| 5 | Local GPU ↔ Workers AI embedding parity (cos ≥ 0.99) | ✅ Pass: mean 1.0000, min 0.9997, top-10 overlap 99.4%. 1M papers in ~3.3 h (max_seq_length 1024, batch 16). | [spike-05-embedding-parity.md](spike-05-embedding-parity.md) | n/a |
| 6 | OpenAlex S3 Parquet scan on free compute | ✅ Light-column scan ~15 min; full records via the API (ADR-024). | [spike-06-openalex.md](spike-06-openalex.md) | Optional free OpenAlex key |
| 7 | DO alarms + WebSocket hibernation on free | ✅ Pass: alarms 0–1 ms late, sockets survive hibernation. | [spike-07-do-alarms-websockets.md](spike-07-do-alarms-websockets.md) | n/a |

## Environment
- Cloudflare account: free plan, no payment method. Worker `rpde` on workers.dev, D1 `rpde-db` (EEUR). Throwaway spike Workers: `rpde-spike-assets`, `rpde-spike-ai`, `rpde-spike-do` (delete after Phase 0). Wrangler login uses a limited OAuth scope set (no billing, DNS or KV scopes).
