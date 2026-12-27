/** Format v2 constants (docs/04-storage-and-index-format.md §2–§3). */

export const MAGIC = Uint8Array.of(0x52, 0x50, 0x44, 0x45); // "RPDE"
export const FORMAT_VERSION = 2;
export const HEADER_BYTES = 32;

/** File kinds (§3.1). 2–6 were v1 kinds and 7 (projection) was retired by ADR-027, 18
 * (feature chunks) by ADR-049. Retired numbers are never reused. */
export const Kind = {
  doc: 1,
  centroids: 8,
  cluster: 9,
  graph: 10,
  idmap: 11,
  suggest: 12,
  entity: 13,
  model: 14,
  lexpack: 15,
  lextail: 16,
  card: 17,
  featureCore: 19,
  featureImpact: 20,
} as const;
export type Kind = (typeof Kind)[keyof typeof Kind];

export const FLAG_DEFLATE = 1;

/** Card, doc and graph blocks hold 512 docs: `blk = doc_id >> 9`. */
export const BLOCK_SHIFT = 9;
export const BLOCK_DOCS = 1 << BLOCK_SHIFT;

/** Pack directory: `tail_file` value meaning "no tail" (§7.4). */
export const NO_TAIL = 0xffff;
export const PACK_ENTRY_BYTES = 24;

/** Builder guards (§2): fail the build above these. */
export const MAX_FILES = 19_000;
export const MAX_FILE_BYTES = 20 * 1024 * 1024;

const pad = (n: number, width: number): string => String(n).padStart(width, "0");

/** Served paths of index files (§2), relative to the site root. */
export const paths = {
  manifest: "idx/manifest.json",
  centroids: (v: number) => `idx/v${v}/vec/centroids.bin`,
  cluster: (v: number, c: number) => `idx/v${v}/vec/k${pad(c, 4)}.bin`,
  model: (v: number) => `idx/v${v}/model/ltr.bin`,
  featureCore: (v: number) => `idx/v${v}/feat/core.bin`,
  featureImpact: (v: number) => `idx/v${v}/feat/impact.bin`,
  pack: (v: number, pack: number) => `idx/v${v}/lex/h${pad(pack, 5)}.bin`,
  tail: (v: number, file: number) => `idx/v${v}/lex/t${pad(file, 4)}.bin`,
  card: (v: number, blk: number) => `idx/v${v}/card/c${pad(blk, 5)}.bin`,
  doc: (v: number, blk: number) => `idx/v${v}/docs/b${pad(blk, 5)}.bin`,
  graph: (v: number, blk: number) => `idx/v${v}/graph/g${pad(blk, 5)}.bin`,
  idmap: (v: number, bucket: number) =>
    `idx/v${v}/idmap/${bucket.toString(16).padStart(2, "0")}.bin`,
  /** arXiv ids of the newest base papers only, so the daily ingest reads one small file. */
  recentArxiv: (v: number) => `idx/v${v}/idmap/recent-arxiv.bin`,
  suggest: (v: number, prefix: string) => `idx/v${v}/suggest/${encodeURIComponent(prefix)}.bin`,
} as const;
