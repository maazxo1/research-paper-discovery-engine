/**
 * Which embedding model the Worker uses for queries, and whether a deployed index was built
 * with it (ADR-009 as amended by ADR-030). Imports only constants, so Node-side test tooling can
 * read it.
 *
 * Papers are embedded once on the local GPU without a prompt; queries go to Workers AI as
 * `queries` with the instruction below. Spike 05b measured local ↔ Workers AI parity at
 * cosine ≥ 0.9967 (papers) and ≥ 0.9995 (queries).
 */
import { MODELS } from "./ai/models.js";

export const EMBED_MODEL = MODELS.embed;
export const EMBED_DIM = 1024;

/**
 * Qwen3-Embedding's query instruction. Workers AI applies the same text by default; it is
 * pinned here so a change of that default cannot silently move query vectors away from the
 * paper vectors in the index. Must equal the pipeline's `QWEN3.query_instruction`.
 */
export const QUERY_INSTRUCTION =
  "Given a web search query, retrieve relevant passages that answer the query";

/** Workers AI price for this model: neurons per million input tokens (pricing page). */
const NEURONS_PER_M_TOKENS = 1075;
/** Tokens the instruction template adds ("Instruct: …\nQuery:"): 23 measured, rounded up. */
const INSTRUCTION_TOKENS = 32;

/**
 * Neurons to reserve before a query embedding: an upper bound, reconciled afterwards with the
 * cost the response reports. Assumes at most one token per two characters, which covers
 * symbol-heavy text; a typical 30-token query costs about 0.03.
 */
export function queryReserve(text: string): number {
  return ((INSTRUCTION_TOKENS + Math.ceil(text.length / 2)) * NEURONS_PER_M_TOKENS) / 1e6;
}

/** Neurons to reserve before embedding papers: at most one token per three characters. */
export function documentReserve(texts: readonly string[]): number {
  const chars = texts.reduce((s, t) => s + t.length, 0);
  return ((chars / 3) * NEURONS_PER_M_TOKENS) / 1e6;
}

/** The manifest fields that identify the embedding space of the paper vectors. */
export interface VectorSpace {
  readonly model: string;
  readonly dim: number;
  readonly query_instruction: string | null;
}

/** True if query vectors from this Worker are comparable with the index's paper vectors. */
export function embedderMatches(v: VectorSpace): boolean {
  return (
    v.model === EMBED_MODEL && v.dim === EMBED_DIM && v.query_instruction === QUERY_INSTRUCTION
  );
}
