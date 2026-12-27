# 02 — Software Requirements Specification

## 1. Product vision
A research-paper discovery engine that answers both *keyword* queries ("BERT distillation") and *research questions* ("how do people reduce hallucination in retrieval-augmented generation without fine-tuning?"). It ranks results by relevance, impact and recency, and lets users explore the literature through citation graphs, similar papers, authors and topics. It runs globally on Cloudflare's edge **at zero cost**.

## 2. Scope

### 2.1 Corpus (v1)
- **Domain:** Computer Science (OpenAlex field "Computer Science") plus arXiv `cs.*` and `stat.ML`, which matches the LitSearch benchmark domain.
- **Size:** **~1M papers** (the free-tier file budget allows up to ~1.2M). Selection rule in [05](05-data-pipeline.md) §2.
- **Freshness:** daily arXiv + OpenAlex deltas, merged weekly into the base index.

### 2.2 Out of scope (v1)
Full-text indexing beyond a small optional subset, non-English UI, user-uploaded papers, in-house author disambiguation, email notifications (RSS feeds instead), paid infrastructure.

## 3. Personas
| Persona | Needs |
|---|---|
| **PhD student** starting a literature review | Natural-language questions, seminal and recent papers, "papers like this", citation graph, reading order |
| **Researcher** tracking a field | Saved searches with feeds, library-based recommendations, emerging topics |
| **Instructor / evaluator** | Explainable rankings, measured quality, database-engineering depth, live demo |

## 4. Functional requirements

### Search
| ID | Requirement | Priority |
|---|---|---|
| FR-1 | Keyword search over title, abstract, authors and venue with BM25F ranking and highlighted snippets | Must |
| FR-2 | Semantic search for natural-language questions (dense retrieval) | Must |
| FR-3 | Hybrid ranking: RRF fusion → GBDT LTR → adaptive cross-encoder | Must |
| FR-4 | Filters: year range, field/subfield, open access, type, min citations, exclude retracted (default on) | Must |
| FR-5 | Fielded syntax: `author:"hinton" year:2018..2022 "exact phrase" -exclude cites:arxiv:1706.03762` | Should |
| FR-6 | Sort: relevance / citations / recent / influential now / seminal (within the relevance pool) | Must |
| FR-7 | Facets (year histogram, fields, venues) over the top results | Should |
| FR-8 | Autocomplete for titles, authors and topics (static, no server cost) | Should |
| FR-9 | Navigational lookup by DOI / arXiv ID / title paste | Must |
| FR-10 | **Deep Search**: LLM plan → multi-query retrieval + HyDE → citation expansion → LLM relevance judgements with reasons, streamed | Must (advanced) |
| FR-11 | **Ask**: an answer synthesised from abstracts, with sentence-level citations that are verified | Should |
| FR-12 | "Why this result?" (per-stage scores and top features) | Should |
| FR-13 | Papers ingested since the last compaction are searchable and marked "new" | Must |

### Paper and graph exploration (served statically)
| ID | Requirement | Priority |
|---|---|---|
| FR-14 | Paper page: metadata, abstract, authors, venue, topics, metrics, OA link, retraction badge, references, citations | Must |
| FR-15 | Similar papers (blend of embedding, co-citation and coupling) | Must |
| FR-16 | Interactive citation/similarity graph (≤ 50 nodes) with an accessible table alternative | Must |
| FR-17 | Reading path: an ordered list of foundational → recent papers for a seed set | Should |
| FR-18 | Citation path between two papers (bounded bidirectional BFS) | Could |
| FR-19 | Export citation (BibTeX, RIS, CSL-JSON) | Should |

### Authors and topics
| ID | Requirement | Priority |
|---|---|---|
| FR-20 | Author page: top papers, h-index (in corpus), co-authors, topics | Should |
| FR-21 | Topic page: papers per year, rising papers | Should |
| FR-22 | Emerging-topics view | Could |

### Users
| ID | Requirement | Priority |
|---|---|---|
| FR-23 | Sign in with GitHub | Should |
| FR-24 | Libraries (collections) with notes, in the browser without an account (ADR-057); synced after sign-in (planned) | Should |
| FR-25 | Suggestions from library papers (ADR-057) | Should |
| FR-26 | Saved searches with a private Atom/RSS feed of new matching papers | Could |
| FR-27 | Account export and deletion | Must (if accounts exist) |
| FR-28 | Bring-your-own LLM key for unlimited Deep/Ask runs (kept only in the browser) | Could |

### Operations
| ID | Requirement | Priority |
|---|---|---|
| FR-29 | Bootstrap corpus build and weekly compaction pipeline with validation gates | Must |
| FR-30 | Daily delta ingest (arXiv, OpenAlex, retractions) | Must |
| FR-31 | Paper deduplication (preprint ↔ published) | Must |
| FR-32 | Health/admin status: budgets, index version, delta size, ingest progress | Should |

## 5. Non-functional requirements
| ID | Category | Requirement |
|---|---|---|
| NFR-1 | **Cost** | **$0/month.** Free tiers only, no payment method. Limits fail closed into documented degradations. |
| NFR-2 | Latency: search | Server p95 ≤ 600 ms (standard), p95 ≤ 400 ms (quick). **Missed for the vector of a new query** (live p95 726 ms, model time; ADR-060) |
| NFR-3 | Latency: paper page | Time-to-content p95 ≤ 800 ms (static fetches) |
| NFR-4 | CPU | Worker `cpuTime` median ≤ 5 ms and p90 ≤ 9 ms per endpoint, and no request stopped (Free limit 10 ms, with room for infrequent overruns; ADR-055) |
| NFR-5 | Deep Search | First results streamed ≤ 8 s, complete ≤ 60 s |
| NFR-6 | Quality | Hybrid + LTR beats the BM25F baseline on LitSearch Recall@20 and nDCG@10 by a statistically significant margin (target ≥ +15 pts R@20) |
| NFR-7 | ANN quality | IVF 10@100 ≥ 0.80 vs exact search (held-out paper queries); gold-paper recall vs exact dense search reported on LitSearch (ADR-027) |
| NFR-8 | Freshness | New arXiv papers collected daily and searchable after the next weekly update (Phase 4). The earlier target, ≤ 24 h, needs daily papers in searches, which is off for CPU reasons (ADR-056) |
| NFR-9 | Capacity | ≥ 40k searches/day and ≥ 1,000 reranked searches/day within the free limits |
| NFR-10 | Availability | Search 99.5% (7-day). Static browsing keeps working when the Worker quota is exhausted. |
| NFR-11 | Security | OWASP ASVS L1 baseline ([13](13-engineering-standards.md) §8) |
| NFR-12 | Privacy | No per-user raw query logs. Export and delete supported. |
| NFR-13 | Accessibility | WCAG 2.2 AA |
| NFR-14 | Reproducibility | Every index version is rebuildable from pinned inputs (stored pipeline output + git SHA) |
| NFR-15 | Maintainability | Standards in [13](13-engineering-standards.md), with CI gates |

## 6. Constraints
- Cloudflare Workers Free: 100k requests/day, 10 ms CPU/invocation, 20k static files × 25 MiB, D1 100k writes/day, Workers AI 10k neurons/day ([03](03-architecture.md) §3).
- Free external compute only: the developer's machine (incl. its RTX 4060 GPU), GitHub Actions (public repo) and releases (private data repo).
- Data licensing ([05](05-data-pipeline.md) §9).

## 7. Acceptance criteria (course demo)
1. Public `workers.dev` URL with search, paper pages, graph view and Deep Search working on ~1M papers.
2. Retrieval ablation table + storage-engine experiments ([08](08-evaluation-plan.md)) with significance tests.
3. Index format spec, size breakdown and free-tier budget report (CPU, requests, neurons, files).
4. Load-test results against the NFR targets.
5. A green CI pipeline demonstrating the standards in [13](13-engineering-standards.md).
