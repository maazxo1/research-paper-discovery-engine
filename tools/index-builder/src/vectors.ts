/**
 * Vector files (doc 04 §8): centroids (hot set) and one sign-code file per IVF cluster. The
 * pipeline already clustered and quantised everything (vectors.py), so this is a layout step:
 * slice the cluster-major codes by `first_doc`.
 */
import { CODE_BYTES, paths, writeCentroids, writeCluster } from "@rpde/index-format";
import type { SampleArrays, SampleMeta } from "./load.js";
import type { OutFile } from "./stores.js";

export function buildVectors(v: number, a: SampleArrays, meta: SampleMeta): OutFile[] {
  const { dim, k, n_docs: n } = meta;
  const check = (ok: boolean, what: string): void => {
    if (!ok) throw new Error(`vector arrays: ${what}`);
  };
  check(a.centroidsQ.length === k * dim, "centroids shape");
  check(a.centroidsScale.length === k, "centroid scales");
  check(a.firstDoc.length === k + 1 && a.firstDoc[k] === n, "first_doc must end at n_docs");
  check(a.codes.length === n * CODE_BYTES, "codes shape");

  const files: OutFile[] = [
    {
      path: paths.centroids(v),
      bytes: writeCentroids({
        k,
        dim,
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
      bytes: writeCluster(a.codes.subarray(lo * CODE_BYTES, hi * CODE_BYTES)),
    });
  }
  return files;
}
