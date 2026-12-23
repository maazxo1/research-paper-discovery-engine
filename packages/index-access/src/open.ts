/**
 * Opening an index: read `idx/manifest.json`, validate it, and refuse to serve an index this
 * code cannot read correctly (doc 04 §4). The format version is checked by the manifest
 * schema; the tokenizer version is checked here, because query terms must be analysed
 * exactly as the builder analysed the documents.
 */
import { type Manifest, parseManifest, paths } from "@rpde/index-format";
import { TOKENIZER_VERSION } from "@rpde/tokenizer";
import type { AssetSource } from "./source.js";

declare const TextDecoder: new (
  label: string,
  opts: { fatal: boolean },
) => { decode(b: Uint8Array): string };

export type UnavailableReason = "no-index" | "bad-manifest" | "tokenizer-mismatch";

export class IndexUnavailableError extends Error {
  constructor(
    readonly reason: UnavailableReason,
    detail: string,
  ) {
    super(detail);
    this.name = "IndexUnavailableError";
  }
}

export interface IndexHandle {
  readonly manifest: Manifest;
  /** `manifest.index_version`, the `v` of every path. */
  readonly v: number;
}

export async function openIndex(source: AssetSource): Promise<IndexHandle> {
  const bytes = await source.get(paths.manifest);
  if (bytes === null) throw new IndexUnavailableError("no-index", "no index is deployed");
  let manifest: Manifest;
  try {
    manifest = parseManifest(JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes)));
  } catch (e) {
    throw new IndexUnavailableError("bad-manifest", `invalid manifest: ${(e as Error).message}`);
  }
  if (manifest.tokenizer_version !== TOKENIZER_VERSION) {
    throw new IndexUnavailableError(
      "tokenizer-mismatch",
      `index built with tokenizer ${manifest.tokenizer_version}, this code has ${TOKENIZER_VERSION}`,
    );
  }
  return { manifest, v: manifest.index_version };
}
