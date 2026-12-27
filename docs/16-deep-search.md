# 16. Deep Search: design

**Status:** built and switched off (`DEEP_ENABLED`) until it passes the gate in section 6 (ADR-043). Replaces the DeepSearchDO design. Evidence: [spike 09](spikes/spike-09-deep-search-models.md), [row F](results/litsearch-sample.md).

## 1. What it is for
A standard search answers in about a second and returns the best matches for one wording. Deep Search takes up to a minute and serves questions where missing a paper matters: "which methods reduce hallucination in summarisation, and how are they evaluated?" It searches several wordings, follows citations, reads the abstracts of the candidates and returns a graded list with a reason for each top paper.

## 2. What others do
| System | Approach | What we take |
|---|---|---|
| [PaSa](https://arxiv.org/abs/2501.10120) (ByteDance) | A crawler agent searches and follows citations; a selector grades each paper. Trained with reinforcement learning | Search + citations + a separate grader. Not the training |
| [SPAR](https://arxiv.org/abs/2507.15245) | Training-free agents: query understanding, retrieval, reference chains, reranking | The pipeline works without training |
| [AstaBench](https://arxiv.org/abs/2510.21652) search loop (Ai2) | *k* rephrasings plus the original query, LLM relevance filter, reformulation from the papers found | The refine round is written from graded papers |
| [DMQR-RAG](https://arxiv.org/abs/2411.13154) | Several rewritten queries, fused | More rewrites are not always better: at most 4 |
| [ScholarCatalyst](https://arxiv.org/abs/2610.02202) | Benchmark | The original question found gold papers the generated queries missed: **it is always searched too** |

None of these results shows a gain on *our* engine, which already has a strong embedder. Section 6 decides that.

## 3. Architecture
The browser runs the search, as in standard search (ADR-031): retrieval costs 15–20 ms of CPU, which a free Worker does not have, and an alarm-driven Durable Object has the same limit. The Worker only calls the models.

```mermaid
sequenceDiagram
  participant B as Browser
  participant W as Worker
  participant M as Workers AI
  B->>W: POST /v1/deep/plan (question)
  W->>M: GLM: 2–4 sub-searches
  W-->>B: sub-searches + run token
  par the question and each sub-search
    B->>B: retrieve + /embed + /rank
  end
  B->>B: fuse (RRF), follow citations, take 60
  loop 6 batches of 10, 3 at a time
    B->>W: POST /v1/deep/grade (token, 10 abstracts)
    W->>M: Clef-Flash
    W-->>B: scores 0–3
  end
  opt too few good papers, first round only
    B->>W: POST /v1/deep/plan (token, best titles)
    B->>B: retrieve, take up to 60 new papers, grade
  end
  B->>W: POST /v1/deep/explain (token, top 10)
  W->>M: GLM: one reason per paper
```

- **Results appear early.** The fused list shows after the first retrieval and is reordered as grades arrive.
- **State lives in the browser tab.** A run survives opening a result and coming back; closing the tab ends it. That loses the old design's resumable runs, and removes a Durable Object class, WebSockets and alarms.
- **It starts only on request.** Opening `/deep?q=…` fills in the question. A shared link or a reload never uses up one of the visitor's runs.
- **Citations:** `expandByCitations` from the first 20 fused papers, reading the graph files the citation map uses.
- **Order:** by grade, ties by the fused order. A paper that was not graded stays below graded related ones (score ≥ 1), and papers scored below 0.5 are left out.
- **Abstracts are read within a limit.** They sit in blocks of 512 papers, about 370 KB each, and 60 papers can be spread over many. Each round reads at most 12 blocks (~4.5 MB), those holding the most candidates. The other papers are graded on the 300-character excerpt on their card. The gate runs with this limit, so any loss counts.

## 4. Limits and abuse
| Risk | Measure |
|---|---|
| Spending the day's allowance | Bucket `deep` (5,500 neurons). Each `plan` reserves its round (125, then 100) and is refused when that does not fit. What a run did not spend goes back when it expires |
| Free use as a general chatbot | Prompts are fixed on the Worker. Outputs are bounded JSON: up to 4 searches of ≤ 12 words, numbers, or reasons of ≤ 25 words |
| Repeated calls | Run token: HMAC-SHA256 over the run id, the question and a 10-minute expiry. The token's purpose is signed too, so a rerank token cannot be used as a run token. BudgetDO counts per run: 2 plans, 12 grade calls, 1 explain |
| One visitor using everything | 3 runs a day per IPv4 address or IPv6 /64 network. Turnstile (free) if that is not enough |
| Instructions hidden in an abstract | Abstracts are delimited as data. Clef can only return numbers. Reasons are shown as plain text |
| A model is retired | Model ids in one place. The writer has a tested alternative (GLM → Llama 3.1 8B fast); error 5028 switches to it and is logged. The grader has none: if grading is unavailable the fused list stands, marked as ungraded |

A login is not needed. When accounts exist, runs can be saved to them.

## 5. Cost of a run
From spike 09's measurements, abstracts cut at 1,500 characters:

| Step | Neurons |
|---|---|
| Plan | 2 |
| 5 query embeddings | < 1 |
| Grade 60 papers | 90 |
| Explain 10 papers | ~22 |
| **One round** | **~115** |
| Second round (plan + 60 papers) | +92 |
| **Two rounds** | **~207** |

5,500 neurons a day buy **26 to 47 runs**. Expected time: plan 1.5 s, retrieval 2–4 s (5 searches, up to ~7 MB of index files at the sample's size; to be measured at 1M), grading about 1 s, reasons 2.6 s. GLM's slowest 5% of calls took over 14 s, so `plan` and `explain` get a timeout: without a plan the question alone is searched, without reasons the list stands.

**First real run** (2026-12-26, one question, local Worker, 98,821-paper index, real models): 6.5 s in one round, with a list on screen after about 2 s. It read 74 index files, 9.1 MB: abstracts 3.4, keyword index 2.4, cards 2.0, vectors 1.0, graph 0.3. One run is an example, not a measurement; time and size are measured again on the 1M index (`pnpm --filter @rpde/web deep`).

## 6. Evaluation
The rules are in ADR-058, written before the first run: 40 development questions choose the settings, all 112 held-out questions are the ship gate against the reranked results, and 100 LitSearch questions are reported once.

| Step | Command |
|---|---|
| Models on this PC | `pnpm --filter @rpde/ai-proxy dev` and a local copy of the site |
| Runs, up to the day's neuron cap | `pnpm --filter @rpde/web deep:eval --name dev --settings …` |
| Grades for papers no one has graded | `rpde full deep judge dev` |
| Choice, gate, LitSearch | `rpde full deep tune`, `gate`, `litsearch` |

Every model answer is stored under its input, so another setting pays only for new answers. Measured on the first questions: about 70 neurons for one round, less than the 115 of the first real run, because the written reasons are left out here.

## 7. Ask mode (not built)
`POST /v1/deep/answer`: GLM writes 3 to 6 sentences from the ten best abstracts, each naming its papers. Clef-Flash then checks each sentence against each cited abstract (`apps/worker/src/deep/check.ts`). A citation that is not supported is removed, then every sentence left without one. Fewer than three good papers, or fewer than two sentences left: no answer, and the page says why. If the checker fails, nothing is shown. The checker must first pass its own test on expert-labelled claims (ADR-059): `rpde full deep checker-pairs`, `pnpm --filter @rpde/web check:eval`, `rpde full deep checker`.
