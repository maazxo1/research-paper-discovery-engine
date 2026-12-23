import { z } from "zod";
import { FORMAT_VERSION } from "./constants.js";

/**
 * `/idx/manifest.json` (doc 04 §4). The Worker loads it once per isolate and refuses to
 * serve when `format_version` or `tokenizer_version` do not match its own code.
 */
export const ManifestSchema = z
  .object({
    index_version: z.number().int().positive(),
    format_version: z.literal(FORMAT_VERSION),
    tokenizer_version: z.string().min(1),
    built_at: z.iso.datetime(),
    git_sha: z.string(),
    corpus: z.object({
      n_docs: z.number().int().nonnegative(),
      snapshot: z.string(),
      delta_watermark: z.iso.datetime(),
    }),
    lexical: z.object({
      avgdl_title: z.number().positive(),
      avgdl_abstract: z.number().positive(),
      k1: z.number().positive(),
      b: z.number().min(0).max(1),
      field_weights: z.object({ title: z.number().positive(), abstract: z.number().positive() }),
      impact_scale: z.number().positive(),
      n_terms: z.number().int().nonnegative(),
      n_packs: z.number().int().positive(),
      n_tail_files: z.number().int().nonnegative(),
      head_cap_bytes: z.number().int().positive(),
      prune_threshold_df: z.number().int().positive(),
      prune_keep: z.number().int().positive(),
      bigram_min_df: z.number().int().positive(),
    }),
    vector: z.object({
      /** Workers AI id of the model that embedded the papers; queries must use the same. */
      model: z.string(),
      dim: z.number().int().positive(),
      /** Instruction prepended to queries (instruction-aware models), or null for none. */
      query_instruction: z.string().nullable(),
      k: z.number().int().positive(),
      code_bits: z.number().int().positive(),
      nprobe_default: z.number().int().positive(),
      nprobe_max: z.number().int().positive(),
      /** Held-out paper queries: share of the exact top 10 / top 100 in the ANN top 100. */
      ann_10_in_100: z.number().min(0).max(1),
      ann_100_in_100: z.number().min(0).max(1),
    }),
    features: z.object({
      chunk_docs: z.number().int().positive(),
      record_bytes: z.number().int().positive(),
      n_chunks: z.number().int().nonnegative(),
      fields: z.array(z.string()),
      subfields: z.array(z.string()),
    }),
    blocks: z.object({
      block_docs: z.number().int().positive(),
      n_blocks: z.number().int().nonnegative(),
    }),
    ltr: z
      .object({
        model_version: z.string(),
        n_trees: z.number().int().positive(),
        features: z.array(z.string()),
      })
      .optional(),
    files: z.object({
      count: z.number().int().nonnegative(),
      bytes: z.number().int().nonnegative(),
      sha256_tree: z.string(),
    }),
  })
  .strict();

export type Manifest = z.infer<typeof ManifestSchema>;

/** Parse and validate a manifest; throws a ZodError with the failing paths. */
export function parseManifest(json: unknown): Manifest {
  return ManifestSchema.parse(json);
}
