/**
 * Vector files (doc 04 §8): projection and centroids (hot set) and one file per IVF cluster.
 * The pipeline already trained PCA + k-means and quantised everything (vectors.py), so this is
 * a layout step: slice the cluster-major arrays by `first_doc`.
 */
import {
  CODE_BYTES,
  paths,
  writeCentroids,
  writeCluster,
  writeProjection,
} from "@rpde/index-format";
import type { SampleArrays, SampleMeta } from "./load.js";
import type { OutFile } from "./stores.js";

export function buildVectors(v: number, a: SampleArrays, meta: SampleMeta): OutFile[] {
  const { dim, proj_dim: projDim, k, n_docs: n } = meta;
  const check = (ok: boolean, what: string): void => {
    if (!ok) throw new Error(`vector arrays: ${what}`);
  };
  check(a.projMean.length === dim, "proj_mean length");
  check(a.projW.length === dim * projDim, "proj_w shape");
  check(a.centroidsQ.length === k * projDim, "centroids shape");
  check(a.centroidsScale.length === k, "centroid scales");
  check(a.firstDoc.length === k + 1 && a.firstDoc[k] === n, "first_doc must end at n_docs");
  check(a.codes.length === n * CODE_BYTES, "codes shape");
  check(a.vQ.length === n * projDim && a.vScale.length === n, "int8 vectors shape");

  const files: OutFile[] = [
    {
      path: paths.proj(v),
      bytes: writeProjection({ dim, projDim, mean: a.projMean, w: a.projW }),
    },
    {
      path: paths.centroids(v),
      bytes: writeCentroids({
        k,
        projDim,
        scale: a.centroidsScale,
        c: a.centroidsQ,
        firstDoc: a.firstDoc,
      }),
    },
  ];
  for (let c = 0; c < k; c++) {
    const lo = a.firstDoc[c] as number;
    const hi = a.firstDoc[c + 1] as number;
    files.push({
      path: paths.cluster(v, c),
      bytes: writeCluster({
        projDim,
        codes: a.codes.subarray(lo * CODE_BYTES, hi * CODE_BYTES),
        v: a.vQ.subarray(lo * projDim, hi * projDim),
        scale: a.vScale.subarray(lo, hi),
      }),
    });
  }
  return files;
}
