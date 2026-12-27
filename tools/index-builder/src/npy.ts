/**
 * NumPy `.npy` (format 1.0–3.0) for the matrices the pipeline and the tools exchange:
 * C-order, little-endian, 2-D, float64 / float32 / int32. One implementation for the
 * builder (LTR parity vectors) and the evaluation runner (query vectors, LTR features).
 */

export type NpyData = Float64Array | Float32Array | Int32Array;

export interface NpyMatrix<T extends NpyData = NpyData> {
  readonly rows: number;
  readonly cols: number;
  readonly data: T;
}

const DESCR = { "<f8": Float64Array, "<f4": Float32Array, "<i4": Int32Array } as const;
type Descr = keyof typeof DESCR;

const descrOf = (d: NpyData): Descr =>
  d instanceof Float64Array ? "<f8" : d instanceof Float32Array ? "<f4" : "<i4";

export function parseNpy(buf: Uint8Array): NpyMatrix {
  const magic = String.fromCharCode(...buf.subarray(0, 6));
  if (magic !== "\x93NUMPY") throw new Error("not an .npy file");
  const major = buf[6] as number;
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const hlen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const hstart = major === 1 ? 10 : 12;
  const header = new TextDecoder().decode(buf.subarray(hstart, hstart + hlen));
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  if (descr === undefined || !(descr in DESCR)) throw new Error(`unsupported dtype in ${header}`);
  if (/'fortran_order':\s*True/.test(header)) throw new Error("Fortran order is not supported");
  const shape = /'shape':\s*\((\d+),\s*(\d+)\)/.exec(header);
  if (shape === null) throw new Error(`expected a 2-D array, got ${header}`);
  const rows = Number(shape[1]);
  const cols = Number(shape[2]);
  const Ctor = DESCR[descr as Descr];
  const off = hstart + hlen;
  if (buf.byteLength - off !== rows * cols * Ctor.BYTES_PER_ELEMENT) {
    throw new Error(".npy payload size mismatch");
  }
  // Copy: the payload offset need not be aligned in the file buffer.
  return { rows, cols, data: new Ctor(buf.slice(off).buffer) };
}

/** Narrows a parsed matrix to the expected element type. */
export function expectNpy<T extends NpyData>(
  m: NpyMatrix,
  Ctor: { new (n: number): T; readonly name: string },
): NpyMatrix<T> {
  if (!(m.data instanceof Ctor))
    throw new Error(`expected ${Ctor.name}, got ${m.data.constructor.name}`);
  return m as NpyMatrix<T>;
}

/** Encodes a C-order little-endian 2-D `.npy` (format 1.0) that NumPy loads as is. */
export function encodeNpy(data: NpyData, rows: number, cols: number): Uint8Array {
  if (data.length !== rows * cols) throw new Error(".npy: data length does not match shape");
  let header = `{'descr': '${descrOf(data)}', 'fortran_order': False, 'shape': (${rows}, ${cols}), }`;
  // Magic (6) + version (2) + length (2) + header + "\n", padded to a multiple of 64.
  header = `${header}${" ".repeat((64 - ((10 + header.length + 1) % 64)) % 64)}\n`;
  const head = new TextEncoder().encode(header);
  const out = new Uint8Array(10 + head.length + data.byteLength);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]);
  new DataView(out.buffer).setUint16(8, head.length, true);
  out.set(head, 10);
  out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), 10 + head.length);
  return out;
}
