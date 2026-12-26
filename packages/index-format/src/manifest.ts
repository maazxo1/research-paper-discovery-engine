// zod/mini: the functional, tree-shakeable build. Full zod was ~830 KB of the Worker bundle
// and slowed every fresh isolate (ADR-031).
import * as z from "zod/mini";
import { FORMAT_VERSION } from "./constants.js";

/**
 * `/idx/manifest.json` (doc 04 §4). The Worker loads it once per isolate and refuses to
 * serve when `format_version` or `tokenizer_version` do not match its own code.
 */
/** Feature columns a citation level can come from. */
export const PRIOR_SIGNALS = ["cites_log", "cite_pctl_age"] as const;
export type PriorSignal = (typeof PRIOR_SIGNALS)[number];

const posInt = z.int().check(z.positive());
const count = z.int().check(z.nonnegative());
const posNum = z.number().check(z.positive());
const unit = z.number().check(z.gte(0), z.lte(1));

export const ManifestSchema = z.strictObject({
  index_version: posInt,
  format_version: z.literal(FORMAT_VERSION),
  tokenizer_version: z.string().check(z.minLength(1)),
  built_at: z.iso.datetime(),
  git_sha: z.string(),
  corpus: z.object({
    n_docs: count,
    snapshot: z.string(),
    delta_watermark: z.iso.datetime(),
  }),
  lexical: z.object({
    avgdl_title: posNum,
    avgdl_abstract: posNum,
    k1: posNum,
    b: unit,
    field_weights: z.object({ title: posNum, abstract: posNum }),
    impact_scale: posNum,
    n_terms: count,
    n_packs: posInt,
    n_tail_files: count,
    head_cap_bytes: posInt,
    prune_threshold_df: posInt,
    prune_keep: posInt,
    bigram_min_df: posInt,
  }),
  vector: z.object({
    /** Workers AI id of the model that embedded the papers; queries must use the same. */
    model: z.string(),
    dim: posInt,
    /** Instruction prepended to queries (instruction-aware models), or null for none. */
    query_instruction: z.nullable(z.string()),
    k: posInt,
    code_bits: posInt,
    nprobe_default: posInt,
    nprobe_max: posInt,
    /** Held-out paper queries: share of the exact top 10 / top 100 in the ANN top 100. */
    ann_10_in_100: unit,
    ann_100_in_100: unit,
  }),
  features: z.object({
    chunk_docs: posInt,
    record_bytes: posInt,
    n_chunks: count,
    fields: z.array(z.string()),
    subfields: z.array(z.string()),
  }),
  blocks: z.object({
    block_docs: posInt,
    n_blocks: count,
  }),
  ltr: z.optional(
    z.object({
      model_version: z.string(),
      n_trees: posInt,
      features: z.array(z.string()),
    }),
  ),
  /** The citation boost (`feat/prior.bin`, ADR-047); absent: no boost. */
  prior: z.optional(z.object({ signal: z.enum(PRIOR_SIGNALS), beta: posNum })),
  files: z.object({
    count: count,
    bytes: count,
    sha256_tree: z.string(),
  }),
});

export type Manifest = z.infer<typeof ManifestSchema>;

/** Parse and validate a manifest; throws a ZodMiniError with the failing paths. */
export function parseManifest(json: unknown): Manifest {
  return ManifestSchema.parse(json);
}
