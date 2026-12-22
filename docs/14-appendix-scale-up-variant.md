# 14 — Appendix: Scale-Up Variant (Paid Plan, Not Built)

> **Status: reference only.** This is the earlier managed-services design, kept for the report's "scalability and future work" section and as a migration path if the corpus ever needs to exceed ~1.2M papers. It requires Workers Paid (~$5/month base plus usage) and is **not** part of the $0 build.

## 1. When it would be needed
| Trigger | Zero-cost limit |
|---|---|
| Corpus > ~1.2–2M papers | 20,000 static-asset files per version |
| > ~60k searches/day | 100k Worker requests/day |
| Heavy LLM features for many users | 10k neurons/day |
| Full-text passages for > ~20k papers | File and size budget |

## 2. Design summary
| Concern | Zero-cost (current) | Scale-up variant |
|---|---|---|
| Lexical | Custom static inverted index, global IDF | SQLite **FTS5 in N hash-sharded D1 databases** (10 GB each), scatter-gather, rank-normalised merge, global-IDF rescoring via aggregated `fts5vocab` stats |
| Dense | Custom static IVF + binary + int8 | **Vectorize** (1024-d, metadata indexes for year/field/type/OA, topK ≤ 100) |
| Catalog / graph | Static doc blocks + CSR | D1 shards with co-located `refs_out` / `cites_in` edge tables (each edge stored twice), 4,096 virtual buckets → N databases via a KV shard map |
| Freshness | D1 delta + weekly compaction | Direct upserts into shards. Queues + embed consumer → Vectorize. Workflows for orchestration. |
| Analytics | EventDO aggregates → offline DuckDB | Pipelines → Iceberg on R2 (R2 Data Catalog) → R2 SQL |
| Full text | Small offline GROBID subset | GROBID in Cloudflare Containers, passage index |
| Deep Search | DO state machine, small LLM, quotas | Workflows + larger LLMs |
| Caching | Static immutability + isolate LRU | KV result cache + Cache API |

## 3. Key mechanics worth keeping in the report
- **Virtual-bucket sharding:** `bucket = xxhash32(id) mod 4096`, with bucket → database mapped in KV. Resharding moves whole buckets (copy, dual-read, flip the map version).
- **Co-located bidirectional edges:** a paper page is a single-shard read, at the cost of about 2× edge storage.
- **Distributed IDF problem:** per-shard BM25 statistics diverge for rare terms. Fix by merging on ranks plus global-IDF rescoring of the top candidates (an experiment comparable to ablation A vs A3 in [08](08-evaluation-plan.md)).
- **Read replication** with D1 Sessions API bookmarks for read-your-writes on user data.

## 4. Migration path from the zero-cost build
The zero-cost index structures map almost one-to-one: the static doc store → D1 `papers` rows, CSR → edge tables, IVF vectors → Vectorize upserts, and the impact index → FTS5 (or keep the static index and add shards only for the catalog). The ranking stack ([06](06-search-ranking.md)), contracts ([07](07-api-spec.md)) and evaluation ([08](08-evaluation-plan.md)) are unchanged, because retrieval sits behind the `LexicalRetriever` / `DenseRetriever` interfaces in `packages/ranking`.

Estimated cost at 2M papers (Dec 2026 pricing, verify): Workers Paid base ~$5/month, Vectorize ~$1/month storage, D1 a few $/month, plus a one-time ~$7 for Workers AI embedding.
