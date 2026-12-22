# Spike 05: Local GPU ↔ Workers AI embedding parity (bge-m3)

- **Date:** 2026-12-22 · **Status:** Done. ✅ Gate passed by a wide margin; one setting fixed (input length).
- **Question:** Do bge-m3 embeddings made on the developer PC (RTX 4060, 8 GB) match the ones Workers AI makes for new papers and queries closely enough (gate: mean cosine ≥ 0.99, min ≥ 0.97) to share one index? How long does the 1M bulk run take?
- **Code:** [`pipeline/spikes/spike05_parity.py`](../../pipeline/spikes/spike05_parity.py). Run with `uv run --group gpu python spikes/spike05_parity.py [max_len:batch ...]` in `pipeline/`.
- **Data:** the same 1,000 arXiv cs.IR/cs.CL/cs.DB title+abstract texts as spike 04, plus 50 short queries (first 6 title words). Workers AI vectors come through `rpde-spike-ai` and are cached, so re-runs cost no neurons (first run: 561 neurons).
- **Local setup:** PyTorch 2.11 + CUDA 12.8, sentence-transformers, `BAAI/bge-m3`, fp16, CLS pooling, L2-normalised (the same pooling Workers AI reports).

## Results
| Local setting | Docs cosine mean / min | Queries cosine mean / min | Top-10 neighbour overlap | Throughput | 1M papers |
|---|---|---|---|---|---|
| max_seq_length 8192, batch 64 | 1.0001 / 0.9997 | 1.0000 / 0.9998 | 99.4% | 2 docs/s (spills out of VRAM) | 113 h |
| max_seq_length 512, batch 64 | 0.9998 / **0.9801** | 1.0000 / 0.9998 | 99.2% | 87 docs/s | 3.2 h |
| **max_seq_length 1024, batch 16** | **1.0001 / 0.9997** | **1.0000 / 0.9998** | **99.4%** | **84 docs/s** | **3.3 h** |
| max_seq_length 1024, batch 32 | 1.0001 / 0.9997 | 1.0000 / 0.9998 | 99.6% | 74 docs/s | 3.8 h |

(Cosines slightly above 1.0 are fp16 rounding.)

## Findings
1. ✅ **Parity is essentially exact** (min 0.9997 vs a 0.97 gate): papers embedded on the PC and queries embedded on Workers AI live in the same vector space. Search rankings agree on 99.4% of top-10 neighbours.
2. ⚠️ **Do not truncate at 512 tokens.** Workers AI reads past 512, so a 512 cut lowers the worst case to 0.980 on long abstracts. Use **max_seq_length 1024** (arXiv title+abstract tops out around 600 tokens).
3. ⚠️ **Watch VRAM.** An 8192 limit with batch 64 overflows the 8 GB card and Windows silently falls back to shared system memory (40× slower). Use **batch 16** at 1024; peak use stays well inside 8 GB.
4. 📌 **Bulk run time: ~3.3 h for 1M papers**, not 1–2 h as estimated. Still a one-time job, checkpointed every 50k rows so it can resume.
5. Spike cost: 561 neurons.
