/**
 * Disk access for the evaluation: the built site as an AssetSource (what the Worker reads
 * through its assets binding), and NumPy `.npy` float32 matrices written by the pipeline.
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { AssetSource } from "@rpde/index-access";
import { encodeNpy, expectNpy, parseNpy } from "@rpde/index-builder/npy";

export function dirSource(root: string): AssetSource {
  return {
    async get(path) {
      try {
        return new Uint8Array(await readFile(join(root, path)));
      } catch (e) {
        if ((e as NodeJS.ErrnoException).code === "ENOENT") return null;
        throw e;
      }
    },
  };
}

export interface Matrix {
  readonly rows: number;
  readonly cols: number;
  readonly data: Float32Array;
  row(i: number): Float32Array;
}

/** A float32 2-D `.npy` with row access (query vectors). */
export function parseNpyF32(buf: Uint8Array): Matrix {
  const { rows, cols, data } = expectNpy(parseNpy(buf), Float32Array);
  return { rows, cols, data, row: (i) => data.subarray(i * cols, (i + 1) * cols) };
}

export { encodeNpy };
