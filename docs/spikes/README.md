# Phase 0 spikes

**Phase 0 is complete (2026-12-23).** Each spike tests one assumption from [10-roadmap.md](../10-roadmap.md) Phase 0. Any assumption that fails gets an ADR in [11-decision-log.md](../11-decision-log.md).

| # | Assumption | Status | Report | Blocked on |
|---|---|---|---|---|
| 1 | Search path ≤ 9 ms CPU p99 | ✅ Local pass (p99 6.1–6.7 ms). Led to ADR-021. | [spike-01-cpu.md](spike-01-cpu.md) | Production `cpuTime` check (Worker now deployed; needs the real search path) |
| 2 | Static-asset limits, `ASSETS` reads, edge caching | ✅ Storage passes (1.88 GiB, 15.4k files). v1 read path failed (24 ms CPU); **v2 read path passes: 4–5 ms CPU** (ADR-025). | [spike-02-static-assets.md](spike-02-static-assets.md) | n/a |
| 3 | D1 FTS5 on free (delta segment) | ✅ Pass (local + remote). Found an FTS column bug and a read-budget problem, both fixed: ADR-022. | [spike-03-d1-fts5.md](spike-03-d1-fts5.md) | n/a |
| 4 | Workers AI neuron cost (embedder, reranker) | ✅ Measured. Budgets corrected (query embeds were off ~40×); rerank needs a 250 ms timeout. | [spike-04-workers-ai.md](spike-04-workers-ai.md) | n/a |
| 5 | Local GPU ↔ Workers AI embedding parity (cos ≥ 0.99) | ✅ Pass: mean 1.0000, min 0.9997, top-10 overlap 99.4%. 1M papers in ~3.3 h (max_seq_length 1024, batch 16). | [spike-05-embedding-parity.md](spike-05-embedding-parity.md) | n/a |
| 5b | Same parity for Qwen3-Embedding-0.6B (bake-off winner), and where the query instruction applies | ✅ Pass: papers mean 0.99989 / min 0.9967, queries min 0.9995, top-10 agreement 98.7%. Instruction only on `queries`; pinned in the Worker (ADR-030). | [spike-05b-qwen3-parity.md](spike-05b-qwen3-parity.md) | n/a |
| 6 | OpenAlex S3 Parquet scan on free compute | ✅ Light-column scan ~15 min; full records via the API (ADR-024). | [spike-06-openalex.md](spike-06-openalex.md) | Optional free OpenAlex key |
| 7 | DO alarms + WebSocket hibernation on free | ✅ Pass: alarms 0–1 ms late, sockets survive hibernation. | [spike-07-do-alarms-websockets.md](spike-07-do-alarms-websockets.md) | n/a |
| 8 | Search CPU on Cloudflare (Phase 2 exit diagnosis) | ❌ Server-side quick search costs 15–20 ms CPU (limit 10 ms): ~3.5 ms/MB to receive asset bytes, compute ~3× slower than this PC. Tuning cannot fix it. **Resolved by ADR-031:** retrieval runs in the browser; the Worker embeds and ranks. | [spike-08-search-cpu-on-cloudflare.md](spike-08-search-cpu-on-cloudflare.md) | n/a (gate results: [cloudflare-exit-check.md](../results/cloudflare-exit-check.md)) |
| 9 | Workers AI models for Deep Search | ✅ The planned model was retired. GLM-4.7-Flash writes, Clef-Flash grades (AUC 0.85 against experts, 1.5 neurons per paper). ADR-043. | [spike-09-deep-search-models.md](spike-09-deep-search-models.md) | n/a |

## Environment
- Cloudflare account: free plan, no payment method. Worker `rpde` on workers.dev, D1 `rpde-db` (EEUR). Throwaway spike Workers: `rpde-spike-assets`, `rpde-spike-ai`, `rpde-spike-do` (delete after Phase 0). Wrangler login uses a limited OAuth scope set (no billing, DNS or KV scopes).
