/**
 * The learning-to-rank model file (`model/ltr.bin`, kind 14; doc 04 §2, doc 06 §5.3): a
 * flattened GBDT ensemble plus its metadata, behind the common header and checksum.
 *
 * Payload (little-endian), arrays ordered widest first so every array is aligned:
 *   u32 nFeatures, u32 nTrees, u32 nNodes, u32 metaLen
 *   meta: UTF-8 JSON (`LtrMeta`), zero-padded to a multiple of 8
 *   f64 threshold[nNodes] · f64 value[nNodes]
 *   i32 roots[nTrees] · i32 left[nNodes] · i32 right[nNodes]
 *   i16 feature[nNodes] · u8 defaultLeft[nNodes] · u8 missing[nNodes]
 * Thresholds and values are float64 so scoring matches LightGBM exactly (parity gate).
 */
import { Kind } from "./constants.js";
import { check, guard } from "./errors.js";
import { openFile, type ReadOptions, writeFile } from "./header.js";
import { utf8Decode, utf8Encode } from "./text.js";

export interface LtrMeta {
  /** Identifies the trained model (e.g. a hash of the dump), recorded in the manifest. */
  readonly modelVersion: string;
  /** Feature names in input order; must equal `@rpde/ranking` FEATURES. */
  readonly features: readonly string[];
  /** Year the age feature is computed against. */
  readonly asOfYear: number;
}

/** Structurally the `@rpde/ranking` FlatForest, so the reader's output scores directly. */
export interface LtrForest {
  readonly nFeatures: number;
  readonly roots: Int32Array;
  readonly feature: Int16Array;
  readonly threshold: Float64Array;
  readonly left: Int32Array;
  readonly right: Int32Array;
  readonly defaultLeft: Uint8Array;
  readonly missing: Uint8Array;
  readonly value: Float64Array;
}

export interface LtrModel {
  readonly meta: LtrMeta;
  readonly forest: LtrForest;
}

const pad8 = (n: number): number => (n + 7) & ~7;

export function writeModel(model: LtrModel): Uint8Array {
  const f = model.forest;
  const nNodes = f.feature.length;
  const nTrees = f.roots.length;
  for (const [name, len] of [
    ["threshold", f.threshold.length],
    ["value", f.value.length],
    ["left", f.left.length],
    ["right", f.right.length],
    ["defaultLeft", f.defaultLeft.length],
    ["missing", f.missing.length],
  ] as const) {
    check(len === nNodes, `model ${name} has ${len} entries for ${nNodes} nodes`);
  }
  check(model.meta.features.length === f.nFeatures, "model meta lists the wrong feature count");
  const meta = utf8Encode(JSON.stringify(model.meta));
  const metaLen = pad8(meta.length);
  const size = 16 + metaLen + 16 * nNodes + 4 * nTrees + 8 * nNodes + 2 * nNodes + 2 * nNodes;
  const buf = new ArrayBuffer(size);
  const dv = new DataView(buf);
  const out = new Uint8Array(buf);
  dv.setUint32(0, f.nFeatures, true);
  dv.setUint32(4, nTrees, true);
  dv.setUint32(8, nNodes, true);
  dv.setUint32(12, meta.length, true);
  out.set(meta, 16);
  let p = 16 + metaLen;
  for (const a of [f.threshold, f.value]) {
    for (let i = 0; i < nNodes; i++, p += 8) dv.setFloat64(p, a[i] as number, true);
  }
  for (let i = 0; i < nTrees; i++, p += 4) dv.setInt32(p, f.roots[i] as number, true);
  for (const a of [f.left, f.right]) {
    for (let i = 0; i < nNodes; i++, p += 4) dv.setInt32(p, a[i] as number, true);
  }
  for (let i = 0; i < nNodes; i++, p += 2) dv.setInt16(p, f.feature[i] as number, true);
  out.set(f.defaultLeft, p);
  p += nNodes;
  out.set(f.missing, p);
  return writeFile(Kind.model, nTrees, out);
}

export function readModel(file: Uint8Array, opts: ReadOptions = {}): LtrModel {
  const { payload } = openFile(file, Kind.model, opts);
  return guard("ltr model", () => {
    check(payload.length >= 16, "model payload too short");
    const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    const nFeatures = dv.getUint32(0, true);
    const nTrees = dv.getUint32(4, true);
    const nNodes = dv.getUint32(8, true);
    const metaRaw = dv.getUint32(12, true);
    const metaLen = pad8(metaRaw);
    const size = 16 + metaLen + 16 * nNodes + 4 * nTrees + 8 * nNodes + 4 * nNodes;
    check(payload.length === size, "model payload size mismatch");
    const meta = JSON.parse(utf8Decode(payload.subarray(16, 16 + metaRaw))) as LtrMeta;
    check(
      typeof meta.modelVersion === "string" &&
        Array.isArray(meta.features) &&
        meta.features.length === nFeatures &&
        Number.isInteger(meta.asOfYear),
      "model meta is malformed",
    );
    let p = 16 + metaLen;
    const f64 = (): Float64Array => {
      const a = new Float64Array(nNodes);
      for (let i = 0; i < nNodes; i++, p += 8) a[i] = dv.getFloat64(p, true);
      return a;
    };
    const i32 = (n: number): Int32Array => {
      const a = new Int32Array(n);
      for (let i = 0; i < n; i++, p += 4) a[i] = dv.getInt32(p, true);
      return a;
    };
    const threshold = f64();
    const value = f64();
    const roots = i32(nTrees);
    const left = i32(nNodes);
    const right = i32(nNodes);
    const feature = new Int16Array(nNodes);
    for (let i = 0; i < nNodes; i++, p += 2) feature[i] = dv.getInt16(p, true);
    const defaultLeft = payload.slice(p, p + nNodes);
    const missing = payload.slice(p + nNodes, p + 2 * nNodes);
    // Structural checks, so a corrupt file can never index out of range or loop forever:
    // children point strictly forward (trees are stored pre-order), features are in range.
    for (const r of roots) check(r >= 0 && r < nNodes, "model root out of range");
    for (let i = 0; i < nNodes; i++) {
      const ft = feature[i] as number;
      if (ft < 0) continue;
      check(ft < nFeatures, "model split feature out of range");
      const l = left[i] as number;
      const r = right[i] as number;
      check(l > i && l < nNodes && r > i && r < nNodes, "model child out of order");
      check((missing[i] as number) <= 2, "model missing type unknown");
    }
    return {
      meta,
      forest: { nFeatures, roots, feature, threshold, left, right, defaultLeft, missing, value },
    };
  });
}
