<p align="center"><img src="docs/assets/banner.svg" width="100%" alt="RPDE. Search a million papers by what they mean. 1,044,636 computer science papers, 19.3 million citations, first search in 1.2 seconds on simulated 4G, $0 to run."></p>

<p align="center">
  <a href="https://rpde.maazmalikmm7.workers.dev"><b>Open the live site</b></a> ·
  <a href="docs/03-architecture.md">Architecture</a> ·
  <a href="docs/11-decision-log.md">Decision log</a> ·
  <a href="docs/README.md">All documents</a>
</p>

<p align="center"><a href="https://github.com/maazxo1/research-paper-discovery-engine/actions/workflows/ci.yml"><img src="https://github.com/maazxo1/research-paper-discovery-engine/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a></p>

Ask *"why do neural networks forget old tasks"* and the first result is a paper that the keyword search did not find at all. It came from the vector index, which matches meaning instead of words:

<p align="center"><img src="docs/assets/screen-search.webp" width="100%" alt="Results for the query. The first paper, Measuring Catastrophic Forgetting in Neural Networks, shows no keyword rank and meaning rank 1."></p>

RPDE is a course project for advanced databases, with one hard rule: **it may never cost anything**. No credit card, no paid tier, no server at home. There is no Elasticsearch and no vector database behind it either. The inverted index, the vector index, the citation graph and the file formats they live in are all written for this project.

## What it does

<table>
<tr>
<td width="72"><img src="docs/assets/icon-meaning.svg" width="52" alt=""></td>
<td width="42%"><b>Searches words and meaning</b><br>Two engines answer every query, and a trained ranker merges them.</td>
<td width="72"><img src="docs/assets/icon-map.svg" width="52" alt=""></td>
<td width="42%"><b>Maps the citations</b><br>What a paper builds on, who built on it, and what is similar, laid out by year.</td>
</tr>
<tr>
<td><img src="docs/assets/icon-why.svg" width="52" alt=""></td>
<td><b>Shows its reasoning</b><br>One tick box reveals how each result ranked for words and for meaning.</td>
<td><img src="docs/assets/icon-operators.svg" width="52" alt=""></td>
<td><b>Understands operators</b><br><code>author:hinton year:2014..2017 distillation</code>, quoted phrases, excluded words, DOIs and arXiv ids.</td>
</tr>
<tr>
<td><img src="docs/assets/icon-retracted.svg" width="52" alt=""></td>
<td><b>Flags retracted papers</b><br>They are hidden from results by default, and their pages say why to be careful.</td>
<td><img src="docs/assets/icon-library.svg" width="52" alt=""></td>
<td><b>Keeps a library</b><br>Collections, notes, BibTeX and RIS export, all stored in the browser. No account needed.</td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="docs/assets/screen-paper.webp" alt="Paper page of Attention Is All You Need"></td>
<td width="50%"><img src="docs/assets/screen-map.webp" alt="Citation map of Attention Is All You Need: citing papers above, references below, similar papers level with it"></td>
</tr>
</table>

## The idea: the limits are the design

A free plan gives very little of some things and an unlimited amount of one. Almost every design choice here follows from that.

| Cloudflare's free plan | What it forced |
|---|---|
| **10 ms** of processor time per request | The search runs in the visitor's browser. The server does three small jobs. |
| **Unlimited** reads of static files | The index *is* static files: immutable, versioned, served by the CDN. |
| **20,000** files per version | Data is packed into blocks, and a file nobody reads is a file too many. |
| **10,000** AI units a day | A budget keeper hands them out. When they run out, search goes on without reranking. |
| **100,000** requests a day | Paper pages and citation maps never touch the server. |

<p align="center"><img src="docs/assets/architecture.svg" width="100%" alt="Architecture. Offline: open sources, a Python pipeline and an index builder. On Cloudflare: a static index of 2.0 GB in 15,849 files, a Worker, Workers AI, the D1 database and a Durable Object. In the browser: two search engines, the results page, paper pages and the citation map."></p>

Publishing a new index is one atomic deploy, and undoing it is one command, because code and index always ship as a single version.

## Life of a search

<p align="center"><img src="docs/assets/search.svg" width="100%" alt="1,044,636 papers in the index; up to 400 from two searches; 150 after fusion; 150 ranked by 79 decision trees; 20 reranked by a model that reads query and paper together."></p>

1. **Words.** The browser hashes each term straight to the file that holds it, so there is no dictionary to download. Every list starts with its best matches, which lets the search stop early.
2. **Meaning.** The Worker turns the query into 1,024 numbers. The browser opens the 8 to 24 nearest of 2,295 clusters and compares that vector with one bit per dimension for each paper. That keeps vectors 32 times smaller than 32-bit floats.
3. **Fusion and ranking.** Reciprocal rank fusion merges the two lists. Then a small LambdaMART model reorders them. It knows nothing about citation counts, because every version that did pushed good but little-cited papers down.
4. **Reranking.** A cross-encoder reads the query next to each of the top 20 papers. The results are already on screen by then, so nobody waits for it.

If the vector is late, keyword results appear first. If the AI, the database or both are down, search still answers.

## The storage engine

<p align="center"><img src="docs/assets/storage.svg" width="100%" alt="Index size in megabytes: paper records 878, inverted index 389, result cards 348, citation graph 230, vector index 136, identifier map 27, ranking features 6."></p>

- **Inverted index:** BM25F scores are computed in advance and stored in one byte. Lists are sorted by score, delta-coded and bit-packed.
- **Vector index:** balanced spherical k-means with sign codes. The true ten nearest papers are among its top 100 results 91% of the time with 16 clusters open, and 94% with 24.
- **Citation graph:** compressed sparse rows in both directions, plus 20 similar papers for each paper.
- **Every format** has a written spec, golden files, round-trip tests and a fuzz test that feeds it random bytes. See the [format specification](docs/04-storage-and-index-format.md).

## Staying up to date

<p align="center"><img src="docs/assets/weekly.svg" width="100%" alt="The weekly merge: collect, merge, rebuild, test, deploy, clear. If a step fails, the old index stays live and nothing is lost. Rehearsed with all papers in 23 minutes and 8.7 GB of memory."></p>

A Cloudflare cron job collects new arXiv papers into D1 and embeds them, a few at a time. The merge into the main index is written and rehearsed at full size, but **not switched on yet**, so the live site does not show papers newer than its index.

## Does it work?

<p align="center"><img src="docs/assets/results.svg" width="100%" alt="Share of the right papers in the first 20 results on LitSearch: keywords only 32.1%, meaning only 51.8%, both merged 53.5%, with the trained ranker 54.6%."></p>

| Measured on the 1M index | Result | Target | |
|---|---|---|---|
| Exact title comes first | 99.5% | 95% | met |
| Surname plus two topic words, top 10 | 88% | 80% | met |
| First search / repeat search, simulated 4G | 1.21 s / 0.24 s | 1.5 s / 0.4 s | met |
| 1,200 searches in 10 minutes on the live server | 0 failed | 0 | met |
| Query vector, 95% of requests | 726 ms | 600 ms | **missed** |
| Daily check: 20 descriptions of known papers | 18 found | 19 | **missed** |

LitSearch is a public benchmark, and nothing here was tuned on it. The best published system finds about 71% on its broad questions, against 39% for our merged search before the ranker. It uses a model with 7 billion parameters on a collection 16 times smaller. Every table, with confidence intervals and significance tests, is in [docs/results](docs/results).

## What did not work

These cost the most time and taught the most:

- **Searching on the server.** The first version ran the whole search in the Worker. In a test on Cloudflare, 156 of 400 searches were stopped for going over the 10 ms limit. That is why the browser does it now.
- **The textbook vector layout.** Shrinking vectors with PCA before searching found only 55% of the 100 nearest papers. Clustering the full vectors and keeping one bit per dimension finds 70% of them, and 94% of the ten nearest.
- **Learning to rank from citations.** The model learned that famous papers are good answers to everything, and made search much worse. It now learns from graded search results.
- **Showing new papers on the same day.** It worked, but a typical ranking request took 6 ms where our own limit is 5. A 20-minute live trial failed on that, and rolled itself back.

The [decision log](docs/11-decision-log.md) has more than 60 entries like these, each with its evidence.

## Built with

| Part | Tools |
|---|---|
| **Web app** | TypeScript, React 19, Vite, TanStack Router and Query, Tailwind CSS |
| **Server** | Cloudflare Workers, Hono, Zod, D1 (SQLite with FTS5), Durable Objects, Workers AI |
| **Search core** | Our own TypeScript packages, shared by browser, server and builder |
| **Pipeline** | Python 3.12, NumPy, PyArrow, PyTorch, LightGBM, uv |
| **Models** | Qwen3-Embedding-0.6B (vectors), bge-reranker-base (reranking), LambdaMART (ranking), Qwen3-8B (grading training data, offline) |
| **Quality** | Vitest, Playwright, pytest, fast-check, Biome, Ruff, mypy strict, GitHub Actions |

```text
apps/web            the web app; runs the search
apps/worker         the API: embed, rank, rerank, daily collection
packages/           tokenizer, query parser, codecs, index format, index access, search, ranking
pipeline/           Python: sources, duplicates, embeddings, clusters, training, evaluation
tools/index-builder turns the pipeline's output into the static index
docs/               design, formats, decisions, results
```

## Run it yourself

You need Node 22.19 or newer and [pnpm](https://pnpm.io). This starts the real app and server on your computer with a small made-up test collection. It needs no account and no keys, and runs without the AI models, so searches use keywords only.

```bash
git clone https://github.com/maazxo1/research-paper-discovery-engine.git
cd research-paper-discovery-engine
pnpm install
pnpm --filter @rpde/web build
pnpm --filter @rpde/worker dev:sample    # http://localhost:8787
```

Run the tests with `pnpm --filter @rpde/worker types && pnpm test`, and the pipeline's with `cd pipeline && uv sync && uv run pytest`.

The full index is not in this repository: it contains publishers' abstracts, which are not ours to hand out. How it is built is described in the [data pipeline](docs/05-data-pipeline.md).

## Where things stand

| | |
|---|---|
| **Live** | Search over 1,044,636 papers, reranking, paper pages, citation maps, retraction flags, and a library kept in the browser |
| **Built, not live** | Weekly merge, and Deep Search, which has to beat normal search in a test before it is switched on |
| **Next** | Deep Search's test, then the first automatic weekly update |

## Data and thanks

Paper data comes from [OpenAlex](https://openalex.org) and [arXiv](https://arxiv.org), retraction notices from [Crossref and Retraction Watch](https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/). Search quality is measured with [LitSearch](https://github.com/princeton-nlp/LitSearch), which builds on S2ORC (ODC-By 1.0). Thank you to arXiv for use of its open access interoperability. This project is not affiliated with any of them.
