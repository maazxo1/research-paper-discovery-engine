/**
 * The learned ranker (doc 06 §5, plan step 3.7): the pipeline's LightGBM dump becomes
 * `model/ltr.bin`, but only if the TypeScript scorer reproduces LightGBM's raw scores on the
 * exported parity vectors (|Δ| < 1e-6) and the model's feature list is the production one.
 */
import { paths, writeModel } from "@rpde/index-format";
import { FEATURES, fromLightGbmDump, type LightGbmDump, predict } from "@rpde/ranking";
import type { OutFile } from "./stores.js";

export const PARITY_TOLERANCE = 1e-6;

export interface LtrInput {
  readonly meta: {
    readonly model_version: string;
    readonly features: readonly string[];
    readonly as_of_year: number;
  };
  readonly dump: LightGbmDump;
  /** Parity inputs (rows × features, NaN = missing) and LightGBM's raw scores. */
  readonly parityX: Float64Array;
  readonly parityY: Float64Array;
}

export interface ModelBuild {
  readonly file: OutFile;
  readonly manifest: { model_version: string; n_trees: number; features: string[] };
  readonly parity: { readonly rows: number; readonly maxDelta: number };
}

/** Throws with every problem found; the caller turns it into a gate failure. */
export function buildModel(v: number, ltr: LtrInput): ModelBuild {
  const problems: string[] = [];
  const want = [...FEATURES];
  if (JSON.stringify(ltr.meta.features) !== JSON.stringify(want)) {
    problems.push("model features differ from @rpde/ranking FEATURES");
  }
  if (!Number.isInteger(ltr.meta.as_of_year)) problems.push("model as_of_year is not a year");
  const forest = fromLightGbmDump(ltr.dump);
  const rows = ltr.parityY.length;
  if (rows === 0) problems.push("no parity vectors");
  if (ltr.parityX.length !== rows * forest.nFeatures) problems.push("parity matrix shape");
  let maxDelta = 0;
  if (problems.length === 0) {
    for (let r = 0; r < rows; r++) {
      const d = Math.abs(
        predict(forest, ltr.parityX, r * forest.nFeatures) - (ltr.parityY[r] as number),
      );
      // A NaN difference (a broken port) is kept: it fails the `<` test below.
      if (Number.isNaN(d) || d > maxDelta) maxDelta = d;
      if (Number.isNaN(maxDelta)) break;
    }
    if (!(maxDelta < PARITY_TOLERANCE)) {
      problems.push(`LTR parity: max |Δ| ${maxDelta} >= ${PARITY_TOLERANCE} over ${rows} rows`);
    }
  }
  if (problems.length > 0) throw new Error(problems.join("; "));
  const bytes = writeModel({
    meta: {
      modelVersion: ltr.meta.model_version,
      features: [...ltr.meta.features],
      asOfYear: ltr.meta.as_of_year,
    },
    forest,
  });
  return {
    file: { path: paths.model(v), bytes },
    manifest: {
      model_version: ltr.meta.model_version,
      n_trees: forest.roots.length,
      features: [...ltr.meta.features],
    },
    parity: { rows, maxDelta },
  };
}
