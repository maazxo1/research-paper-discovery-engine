# Spike 05b: Local GPU ↔ Workers AI embedding parity (Qwen3-Embedding-0.6B)

- **Date:** 2026-12-23 · **Status:** Done. ✅ Gate passed; led to ADR-030.
- **Question:** The embedder bake-off picked Qwen3-Embedding-0.6B ([results](../results/embedder-bakeoff.md)). Do the paper vectors already computed on the developer PC match what Workers AI (`@cf/qwen/qwen3-embedding-0.6b`) makes for new papers, and do Workers AI query vectors match the local query vectors the evaluation uses? Same gate as spike 05: mean cosine ≥ 0.99, min ≥ 0.97. Qwen3 adds a question that bge-m3 did not have: it is instruction-aware, so where does Workers AI apply the instruction?
- **Code:** [`pipeline/spikes/spike05b_qwen3_parity.py`](../../pipeline/spikes/spike05b_qwen3_parity.py); the throwaway `rpde-spike-ai` Worker gained a `field` (`text` / `documents` / `queries`) and `instruction` parameter. Run with `uv run --group gpu python spikes/spike05b_qwen3_parity.py` in `pipeline/`. Workers AI vectors are cached in `data/spike/`, so re-runs cost no neurons.
- **Data:** 1,000 random papers of the 98,821-paper sample (seed 20261223); the local side is the **cached index matrix itself**, not a re-encode. 200 short queries (first 6 title words of other sample papers; no LitSearch text, which is test-only).

## The instruction
The [input schema](https://developers.cloudflare.com/workers-ai/models/qwen3-embedding-0.6b/) has `queries` (with an optional `instruction`, default *"Given a web search query, retrieve relevant passages that answer the query"*), `documents`, and `text` (an alias for `documents`). Measured on one query:

| Request | Prompt tokens | Vector |
|---|---|---|
| `queries`, no instruction given | 25 | v₁ |
| `queries` + that instruction explicitly | 25 | v₁ (identical) |
| `text` = `"Instruct: {instruction}\nQuery:{query}"` by hand | 25 | v₁ (identical) |
| `documents` | 6 | different (no instruction) |

So Workers AI wraps queries in exactly the model card's template (the sentence-transformers `query` prompt the pipeline uses), and leaves documents bare. The Worker pins the instruction explicitly anyway (ADR-030).

## Results
| Check | Result |
|---|---|
| Papers: local index matrix vs Workers AI `documents` | mean cosine **0.99989**, min **0.9967** |
| Papers longer than 1,024 tokens (local truncates there, Workers AI reads to 8,192) | 2 of 1,000; the min above is one of them |
| Queries: local `query` prompt vs Workers AI `queries` | mean **0.99990**, min **0.9995** |
| Top-10 agreement, Workers AI query × local papers vs all-local (what production serves) | **98.7%** |
| Top-10 agreement, all Workers AI vs all local (delta papers) | 98.2% |
| Cost | 231.4 neurons per 1,000 papers (215 tokens each); 6.2 neurons per 200 queries (29 tokens each, 0.031 per query) |

## Findings
1. ✅ **Parity holds** for both papers and queries, well above the gate. Papers embedded on the PC and on Workers AI share one space, and so do the two query paths.
2. 📌 **Use `queries` for queries and `documents` for papers**, never `text` for queries: `text` gets no instruction, which is the paper side.
3. 📌 **Pin the instruction.** It equals the current default, but the default is a property of the hosted model, not of our code.
4. 📌 **Cost:** a query costs ~0.031 neurons (bge-m3: ~0.018), because the instruction adds ~23 tokens. A new paper costs ~0.23.
5. Spike cost: 238 neurons.
