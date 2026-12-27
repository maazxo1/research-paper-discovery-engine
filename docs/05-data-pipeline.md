# 05 — Data Pipeline: Sourcing, Processing, Index Build, Freshness

All batch work runs on **free compute**: the developer's PC (RTX 4060 GPU) and GitHub Actions (public repo). The state between weekly runs lives in the releases of a **private GitHub repository** (ADR-042). The only Cloudflare-side ingestion is the small daily delta.

```mermaid
flowchart TB
  subgraph Bootstrap["One-time bootstrap (developer PC)"]
    S1[Select corpus\nDuckDB over OpenAlex S3 Parquet] --> S2[Normalise\nabstracts, cleaning, lang]
    S2 --> S3[Entity resolution\nDOI / arXiv / fuzzy title]
    S3 --> S4[(HF: corpus.parquet @rev)]
    S4 --> S5[Embed on local GPU\n+ parity check]
    S5 --> S6[(HF: vectors.parquet fp16 @rev)]
  end
  subgraph Weekly["Weekly compaction (GitHub Actions)"]
    W1[Export D1 delta] --> W2[Merge into corpus\n+ vectors]
    W2 --> W3[Graph metrics\nPageRank, CiteRank, sim]
    W3 --> W4[Index build - TS\n/idx/vN+1]
    W4 --> W5[Validate + recall check]
    W5 --> W6[Eval gate]
    W6 --> W7[wrangler deploy]
    W7 --> W8[Purge compacted delta]
    W2 --> W9[(HF: new revision)]
  end
  subgraph Daily["Daily (Worker cron)"]
    D1x[arXiv OAI-PMH + OpenAlex delta\n+ Retraction Watch] --> D2[normalise + dedup via idmap]
    D2 --> D3[(D1 delta_papers + FTS5)]
    D3 --> D4[Workers AI embed ~850 neurons]
  end
  S4 --> W2
  S6 --> W2
  D3 --> W1
```

## 1. Sources

| Source | Use | Access (free) | Licence / terms |
|---|---|---|---|
| **OpenAlex snapshot** | Corpus selection on light columns (§2 step A) | Public S3 bucket, no sign-in. Read Parquet in place with DuckDB `httpfs` (744 GB total; ~11 GB read). | CC0. **No plaintext abstracts** (inverted index only). See §9. |
| **OpenAlex API** | Full records of selected papers (§2 step B), daily deltas (`from_updated_date`) | Free key: $1/day of usage (~10k list requests); no key: $0.10/day | CC0 |
| **arXiv OAI-PMH** (`export.arxiv.org`) | New CS preprints daily, abstracts | Free, rate-limited (honour `Retry-After`) | Metadata CC0 |
| **arXiv metadata (OAI-PMH bulk harvest)** | Bootstrap abstracts for arXiv papers | Free, no account; resumable harvest (~1 day at the polite rate) | CC0 metadata |
| **Crossref Retraction Watch** | Retraction flags | Daily CSV (GitLab) / REST | Open, attribution requested |
| **Semantic Scholar datasets** (optional) | Citation contexts and intents | Free API key | Attribution, licence check per dataset |
| **LitSearch** (`princeton-nlp/LitSearch` on Hugging Face) | Evaluation queries with gold papers, and their corpus (~64k ML/NLP papers, title + abstract) for the Phase 1–2 sample | Free download, no account | Corpus derived from S2ORC: **ODC-By 1.0**, attribution required (shown in the site footer and on `/about/data`); queries from the LitSearch release (cite Ajith et al., 2024) |

## 2. Corpus selection (bootstrap)

### 2.0 Phase 1–2 sample (built)
Before the 1M build, Phases 1–2 run on a ~100k sample that contains every LitSearch gold paper, so search quality can be measured (08 §5). `uv run rpde sample corpus` builds it:
1. LitSearch corpus (64,183 papers) with its S2ORC external ids (DOI, MAG, arXiv).
2. Each LitSearch paper is matched to OpenAlex by MAG id, then DOI (`ids.mag` / `doi` filters, 100 ids per request), adding OpenAlex ids, venue, dates, citation counts and references.
3. 40,000 more CS papers from the step B filter: the 20k most cited plus two seeded random samples of 10k.
4. Deduplication (§4).

Measured on 2026-12-23: **52,924 of 64,183 LitSearch papers (82.5%) matched** in OpenAlex; after merging 3,082 duplicates the sample has **98,821 papers**; it took **798 API requests** (8% of the free daily allowance) and ~27 min. Unmatched LitSearch papers keep their S2 corpus id as their public key (`s2:…`, 04 §10). S2 sometimes lists a preprint and its published version as two records; dedup merges them and keeps the dropped S2 ids as **aliases** (`s2_aliases`), so LitSearch gold labels on either record resolve. 535 papers carry 775 aliases, and **all LitSearch gold papers are in the index** (before aliases, 3 were lost to merges). Step A below is not needed for the sample and runs with the 1M build in Phase 3.

### 2.1 Full corpus (Phase 3)
Target: **~1M CS papers**. Measured in [spike 06](spikes/spike-06-openalex.md): the works snapshot is **744 GB** (1,898 Parquet files, ~465M works). Abstracts (216 GB), authorships (111 GB) and references (35 GB) dominate, and the selected papers are spread over every file, so reading heavy columns from S3 would download most of ~390 GB. Selection therefore runs in two steps (ADR-024).

**Step A: select on light columns (S3 Parquet, ~11 GB, ~15 min).** Only small columns are read, via Parquet column pruning (measured 572k rows/s).
```sql
-- pipeline/sql/select_corpus.sql   (DuckDB httpfs; anonymous HTTPS, no account)
CREATE TABLE candidates AS
SELECT id, publication_year, type, language, cited_by_count, is_retracted,
       primary_topic.field.id AS field, primary_topic.subfield.id AS subfield
FROM read_parquet('https://openalex.s3.amazonaws.com/data/parquet/works/**/*.parquet', union_by_name = true)
WHERE primary_topic.field.id = 'https://openalex.org/fields/17'      -- Computer Science
  AND publication_year >= 2000
  AND type IN ('article','preprint','proceedings-article');
```
**Ranking cut to ~1M:** keep all papers from the last 3 years plus all arXiv papers, then fill by `cited_by_count` descending within (year, subfield) strata. This prevents old, highly cited papers from crowding out recent ones. The cut rule is recorded in the dataset card. Output: `selected_ids.parquet`.

**Step B: fetch full records (OpenAlex API, free key).** Page the API with the same filter plus `has_abstract:true`, 200 works per request with `select=` limited to the needed fields (~14 KB/work), and keep only selected ids. The filter `primary_topic.field.id:17, has_abstract:true, publication_year:2015-2026, cited_by_count:>4` matched 1.59M works (≈ 8k requests). With a free key ($1/day ≈ 10k list requests) this finishes in **one day**; without a key ($0.10/day ≈ 1k requests) it takes ~8 days. Over-limit requests are refused, never billed. The job is resumable: results are written per page and pages are partitioned by `publication_year`, so an expired cursor only restarts one partition.

## 3. Normalisation
- **Abstracts:** use the arXiv abstract when an arXiv ID exists (CC0). Otherwise reconstruct from the OpenAlex inverted index ([01](01-research-report.md) §4). Strip HTML/JATS, collapse whitespace, and drop boilerplate (publisher copyright, "This article has been retracted").
- **Language:** fastText `lid.176`. Keep English for v1 and record `lang`.
- **Titles:** NFC, strip trailing periods and HTML entities.
- **Authors:** keep OpenAlex author IDs (already disambiguated) plus display names. The first 10 are stored per paper.
- **Retractions:** `rpde retractions` downloads the Retraction Watch list, and every index step sets `flags.retracted` from it or from OpenAlex. The list is applied at build time, so a paper retracted after it was merged is marked within a week, and a reinstated one is cleared. On 2026-12-26 the full corpus held 5 retracted papers, the same 5 in both sources.

## 4. Entity resolution (paper deduplication)
- **Blocking:** exact DOI · exact arXiv ID (version stripped) · `norm_title_key` (first 60 alphanumeric chars of the lowercased, accent-free title) + first-author surname.
- **Matching:** title 3-shingle Jaccard ≥ 0.90 ∧ |Δyear| ≤ 2 ∧ (same first author ∨ ≥ 50% surname overlap).
- **Clustering:** union-find over matched pairs. Canonical = the published version (venue + DOI), else the most cited. Merge reference sets, and redirect citations to the canonical paper.
- **Aliases:** all member IDs go into the ID map (§4 of [04](04-storage-and-index-format.md)), so any identifier resolves.
- **Quality:** checked by gates (no duplicate DOI or arXiv id, every benchmark paper still present), not by hand-labelled pairs.

## 5. Embeddings
| Step | Detail |
|---|---|
| Model | **Qwen3-Embedding-0.6B** (ADR-030), the bake-off winner among models that exist **both** on Workers AI **and** as open weights ([08](08-evaluation-plan.md) §5, [results](results/embedder-bakeoff.md)). Defined once in `pipeline/src/rpde_pipeline/embed.py` (`EMBEDDER`); every cached matrix carries a `*.meta.json` tag (model, prompt, max length) and is reused only for an exact match, because two models' vectors have the same shape |
| Input | `"{title}. {abstract}"`, `max_seq_length` **1024** (not 512: Workers AI reads past 512, and a 512 cut drops worst-case parity to 0.98; spike 05). The 882 papers over 1,024 tokens (0.08%) are embedded again at full length, as Workers AI does (ADR-046). Query side: the model's query instruction, if any. |
| Bulk run | Once, on the developer PC's RTX 4060 (`uv run rpde embed`, sentence-transformers, fp16, last-token pooling, L2-normalised, **batch size 16** to stay inside 8 GB VRAM), saving every 4,096 papers so it can resume. **Measured on the full corpus: 60–140 papers/s falling to ~35 as abstracts get longer.** |
| **Parity check (gate)** | 1,000 random papers embedded on both the local GPU and Workers AI. Require **mean cosine ≥ 0.99 and min ≥ 0.97**. If it fails: fix tokenisation/pooling/normalisation, else fall back to drip-embedding on Workers AI (≈ 560k neurons for 1M papers: ~56 days of the entire free quota, so months alongside search; run by cron). |
| Storage | `vectors.f16.npy` (one row per corpus row) in the private data repository's releases |
| Daily | New papers embedded via Workers AI in the cron (~1.5k/day ≈ 850 neurons at 0.56/paper, measured in spike 04) |

## 6. Graph and derived features (Python, SciPy)
| Feature | Method |
|---|---|
| In-corpus edges | `referenced_works` ∩ corpus, merge redirects applied. Drop self-loops and edges where the citing paper is > 1 year older than the cited one. |
| PageRank | Power iteration, d = 0.5 (shallow citation chains), tolerance 1e-9 |
| CiteRank | Teleport ∝ exp(−age/τ). Start with α = 0.5, τ = 2.6 y, then tune τ ∈ {1, 2, 2.6, 4, 8} against LTR nDCG. |
| Age-normalised citation percentile | percentile of `cited_by_count` within (year, field) |
| Citation velocity | citations in the last 2 years (`counts_by_year`) |
| Co-citation / coupling | Sparse `AᵀA` / `AAᵀ` with IDF down-weighting of hubs, cosine-normalised, top-k per row in 20k-row chunks |
| `similar` (top-20) | `w_e·emb_sim + w_c·cocite + w_b·coupling`, weights fit by logistic regression on held-out citation prediction. Embedding top-k from faiss (exact inner product on GPU or IVF on CPU). |
| Venue prior | Smoothed mean `cite_pctl_age` of the venue's papers |
| Author entities | h-index (in corpus), top papers, co-authors, topics |
| Topic stats | papers/year per topic, 3-year CAGR, rising papers (velocity) |

## 7. Index build (`tools/index-builder`, Node 22, TypeScript)
```
pnpm --filter @rpde/index-builder build-index --in ../../out/full --out ../../out/full/site --index-version 5 --ltr-model ../../out/sample/ltr/model
```
The input is the hand-off of `rpde <profile> index` (`export.py`): `docs.parquet` in doc-id order (cluster-major), `graph.parquet`, the vector and similar-paper arrays, `meta.json`, and the trained ranker in `ltr/model`. Documents **stream** through `IndexBuilder`, so memory does not hold the corpus (ADR-036):

1. **Per document:** card and doc blocks, paper features, id-map keys, and lexical entries (`@rpde/tokenizer`) spilled to 64 partitions by term hash.
2. **Lexical index**, one partition at a time: drop bigrams with df < 10, BM25F **impacts**, the exact global quantile for the u8 scale, pruning of long lists, head/tail split, then **hashed packs and tail files**.
3. **Vectors** (clustered and quantised by the Python step, ADR-027): int8 centroids and one 1024-bit sign-code file per cluster.
4. **Graph blocks** (OUT/IN/SIM) and the **learned ranker** (`model/ltr.bin`).
5. **Validation (hard gates, all reported together):**
   - file count ≤ 19,000 and max file ≤ 20 MiB
   - every file's checksum and header verified with the **production reader code**
   - ANN 10@100 ≥ 0.80 vs exact search on 1,000 held-out paper queries (doc 04 §8)
   - up to 10,000 evenly spaced docs, read back from the written files, decode identically to the source rows
   - the title terms of about 200 of those docs lead back to the paper (ranking quality is checked by the behaviour tests, doc 08)
   - `Σ OUT edges == Σ IN edges`; every LitSearch gold paper present; LTR parity |Δ| < 1e-6
6. Write `manifest.json` (stats, recall, hashes) and move the staged index into place. `build-report.json` records counts, sizes and peak memory.

## 8. Freshness

### 8.1 Daily delta (Worker cron, every 2 minutes; ADR-040)
Each run does **one step** and saves its position in the same D1 transaction as its data, so it fits in 10 ms of CPU (network waits do not count) and can be repeated safely. Runs alternate between the two steps; one with nothing to do gives its turn to the other. Code: `apps/worker/src/ingest/`.
1. **Harvest:** one page of 25 from the arXiv query API, `(cat:cs.* OR cat:stat.ML) AND submittedDate:[from TO to]`, newest first. A sweep starts after 02:00 UTC and covers the last 7 days (28 days before the index build on a first deployment, in 7-day windows). Withdrawn papers and entries without a title or abstract are dropped. Papers in `idmap/recent-arxiv.bin` or already in `delta_papers` are skipped; the rest are inserted with their FTS rows and counters. A failed page is retried on later runs, and passed over after 360 failures in a row (about a day, longer than arXiv is usually down).
2. **Embed:** the 8 oldest papers without a vector, as the same `"{title}. {abstract}"` text the base corpus was embedded from, charged to `embed_delta`. Vectors go to `delta_papers.vec` and sign codes to `delta_vec_pack`.

OpenAlex is not a daily source: its created/updated filters need a paid plan. The weekly job queues other publishers' papers through the free `from_publication_date` filter (§8.2).

Write budget: about 800 papers a day at about 3 rows each, plus an update each and one state row per run: under 10k rows/day (limit 100k).

### 8.2 Weekly merge (`.github/workflows/weekly.yml`, Sunday 03:00 UTC + manual; ADR-042)
Code: `pipeline/src/rpde_pipeline/weekly/`. The pipeline output of the live index is kept between runs in a release (`index-vN`) of a separate **private** GitHub repository, because it contains publishers' abstracts (§9). The workflow refuses to use a public one.

| Step | Command | What it does |
|---|---|---|
| Merge | `rpde weekly merge` | Reads the embedded new papers from D1, adds OpenAlex metadata, matches them against the corpus (§4.2 rules) and appends the new ones. Existing papers keep their row. |
| Index | `rpde weekly index` | Clusters, citation scores and export for the new corpus; similar papers are updated, not rebuilt (ADR-041). CPU only. |
| Build | `build-index` | The static files, with all builder gates (§7). |
| Quality gate | `rpde weekly check` | LitSearch R@20 and nDCG@10 of the production order may be at most 0.02 below the last full build's (`rpde weekly reference`). |
| Free space | `rm` | The previous corpus and the builder's inputs, once the gate has passed. |
| Deploy, smoke test | `wrangler deploy`, `smoke` | The live site must answer from the new version. |
| Store | `gh release create` | The new pipeline output, for the next run. |
| Purge | `rpde weekly purge` | Checks that the live site serves the merged index, then removes exactly the merged papers from D1, 500 at a time. Safe to repeat (ADR-062). |
| Intake | `rpde weekly intake` | Queues recent journal and conference papers in D1: the Worker embeds them, and the next merge takes them in. |

- **Nothing is lost on failure:** a failed step stops the job, and the purge runs only after the new index is live, tested and stored. Until then the new papers keep being served from D1. Running the job again is safe: papers already merged are recognised.
- **Only a complete prefix is merged:** papers are embedded oldest first, and the merge stops at the first one without a vector. Papers stored or embedded while the job runs wait for the next week.
- **Version numbers are never reused** (`1000 + 10 × run + attempt`): browsers cache `/idx/vN` forever, and after a rollback "live + 1" would name a second, different build (ADR-061).
- **Rehearsed at full size** on 2026-12-27 with `tools/rehearse-weekly.py` (ADR-061): 23 minutes, 8.7 GB of memory, 9.7 GB of disk.
- **Rollback:** `wrangler rollback` restores the previous index. After a purge, the merged papers are missing from search until the next deploy, but not lost: they are in the stored output.
- **A revised abstract is not taken over**, because the stored vector was computed from the first one.
- **Secrets:** `CLOUDFLARE_API_TOKEN` (Workers deploy + D1 edit), `CLOUDFLARE_ACCOUNT_ID`, `OPENALEX_API_KEY`, `STATE_TOKEN` (contents access to the private data repository only); variables `SITE_URL`, `STATE_REPO` and `WEEKLY_ENABLED` (scheduled runs stay off until it is `true`).

## 9. Licensing and data governance
- **Abstract redistribution:** OpenAlex deliberately does not ship plaintext abstracts. Our policy:
  1. arXiv abstracts (CC0) are displayed and indexed.
  2. For non-arXiv papers, the abstract is **indexed** (used to build the search index) and **displayed with a link to the source**. The **data repository, which holds reconstructed abstracts, is private**.
  3. If a publisher objects, its abstracts can be left out of the doc store at the next weekly build.
- **Attribution page** (`/about/data`, linked from every footer): OpenAlex (CC0, citation), arXiv (acknowledgement), Crossref/Retraction Watch, and LitSearch/S2ORC (ODC-By 1.0: attribution required; the site footer carries it on every page).
- **Lineage:** every built index records its snapshot name and the git SHA in `manifest.json`.
- **PII:** none in the corpus beyond public author names. User data lives only in D1 (§13 of [04](04-storage-and-index-format.md)).

## 10. Data quality gates (block deploy)
| Check | Threshold |
|---|---|
| % docs with abstract | ≥ 85% |
| Duplicate DOI/arXiv across docs | 0 |
| ANN 10@100 | ≥ 0.80 |
| Edge symmetry | exact |
| Canary Recall@20 vs previous version | drop ≤ 2 points |
| Retraction flags applied | count matches `retractions` ∩ corpus |
