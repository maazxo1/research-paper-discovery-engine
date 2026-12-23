/**
 * Disk access for the evaluation: the built site as an AssetSource (what the Worker reads
 * through its assets binding), and NumPy `.npy` float32 matrices written by the pipeline.
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { AssetSource } from "@rpde/index-access";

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

/** Parses a C-order little-endian float32 2-D `.npy` (format 1.0–3.0). */
export function parseNpyF32(buf: Uint8Array): Matrix {
  const magic = String.fromCharCode(...buf.subarray(0, 6));
  if (magic !== "\x93NUMPY") throw new Error("not an .npy file");
  const major = buf[6] as number;
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const hlen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const hstart = major === 1 ? 10 : 12;
  const header = new TextDecoder().decode(buf.subarray(hstart, hstart + hlen));
  if (!/'descr':\s*'<f4'/.test(header)) throw new Error(`expected <f4, got ${header}`);
  if (/'fortran_order':\s*True/.test(header)) throw new Error("Fortran order is not supported");
  const shape = /'shape':\s*\((\d+),\s*(\d+)\)/.exec(header);
  if (shape === null) throw new Error(`expected a 2-D array, got ${header}`);
  const rows = Number(shape[1]);
  const cols = Number(shape[2]);
  const off = hstart + hlen;
  if (buf.byteLength - off !== rows * cols * 4) throw new Error(".npy payload size mismatch");
  // Copy: the payload offset need not be 4-byte aligned in the file buffer.
  const data = new Float32Array(buf.slice(off).buffer);
  return { rows, cols, data, row: (i) => data.subarray(i * cols, (i + 1) * cols) };
}
