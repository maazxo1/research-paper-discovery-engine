/**
 * CLI: build the static index from the pipeline output.
 *
 *   pnpm --filter @rpde/index-builder build-index -- \
 *     [--in ../../out/sample] [--out ../../out/sample/site] [--index-version 1] \
 *     [--built-at 2026-12-23T00:00:00Z] [--snapshot litsearch+openalex-sample] [--ltr-model dir] [--no-ltr] \
 *     [--boost 1]
 *
 * The learned ranker is `{in}/ltr/model/model.json` (from `rpde <profile> ltr train`) and must
 * pass the parity gate; the build fails without one. `--ltr-model <dir>` ships another
 * exported model (an ablation candidate under `{in}/ltr/candidates/`); `--no-ltr` builds without.
 * `--boost` adds the citation boost of ADR-047, which no gate has passed so far.
 *
 * Documents stream through `IndexBuilder`; files are built in `{out}/.build-v{N}` and moved to
 * `{out}/idx/v{N}` with `{out}/idx/manifest.json` only when every gate passes. Exits non-zero,
 * leaving any earlier index untouched, otherwise. `{in}/build-report.json` records the counts
 * and the peak memory.
 */
import { execFileSync } from "node:child_process";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { paths } from "@rpde/index-format";
import { type BuildReport, type EvalQuery, GateError, IndexBuilder } from "./build.js";
import { openCorpus } from "./load.js";
import type { LtrInput } from "./model.js";
import { expectNpy, parseNpy } from "./npy.js";
import { DiskSink } from "./sink.js";
import { DiskSpill } from "./spill.js";

const REPO = resolve(import.meta.dirname, "../../..");

function gitSha(): string {
  try {
    return execFileSync("git", ["rev-parse", "HEAD"], { cwd: REPO, encoding: "utf8" }).trim();
  } catch {
    return "unknown";
  }
}

/** The exported model and its parity vectors, or undefined when none was trained. */
async function loadLtr(dir: string): Promise<LtrInput | undefined> {
  let raw: string;
  try {
    raw = await readFile(join(dir, "model.json"), "utf8");
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw e;
  }
  const { meta, dump } = JSON.parse(raw) as Pick<LtrInput, "meta" | "dump">;
  const npy = async (name: string) =>
    expectNpy(parseNpy(new Uint8Array(await readFile(join(dir, name)))), Float64Array);
  const x = await npy("parity.X.f8.npy");
  const y = await npy("parity.y.f8.npy");
  if (x.rows !== y.rows) throw new Error("parity X and y row counts differ");
  return { meta, dump, parityX: x.data, parityY: y.data };
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      in: { type: "string", default: join(REPO, "out/sample") },
      out: { type: "string", default: join(REPO, "out/sample/site") },
      "index-version": { type: "string", default: "1" },
      "built-at": { type: "string" },
      snapshot: { type: "string", default: "litsearch+openalex-sample" },
      "ltr-model": { type: "string" },
      "no-ltr": { type: "boolean", default: false },
      boost: { type: "string" },
    },
  });
  const inDir = resolve(values.in);
  const outDir = resolve(values.out);
  const indexVersion = Number(values["index-version"]);
  if (!Number.isInteger(indexVersion) || indexVersion < 1) throw new Error("bad --index-version");

  const seconds = (since: number): string => `${((performance.now() - since) / 1e3).toFixed(1)} s`;
  const t0 = performance.now();
  const input = await openCorpus(inDir);
  const evalQueries = JSON.parse(
    await readFile(join(inDir, "litsearch-queries.json"), "utf8"),
  ) as EvalQuery[];
  console.log(`opened a corpus of ${input.meta.n_docs} docs in ${seconds(t0)}`);

  if (values["no-ltr"] && values["ltr-model"] !== undefined) {
    throw new Error("--no-ltr and --ltr-model exclude each other");
  }
  const modelDir = resolve(values["ltr-model"] ?? join(inDir, "ltr/model"));
  const ltr = values["no-ltr"] ? undefined : await loadLtr(modelDir);
  if (!values["no-ltr"] && ltr === undefined) {
    // An index without its ranker answers worse and says nothing: that must be asked for.
    throw new Error(`no model.json in ${modelDir}: pass --ltr-model <dir>, or --no-ltr`);
  }
  console.log(
    ltr === undefined ? "no learned ranker: RRF order" : `learned ranker ${ltr.meta.model_version}`,
  );

  const t1 = performance.now();
  const staging = join(outDir, `.build-v${indexVersion}`);
  await rm(staging, { recursive: true, force: true });
  const spill = new DiskSpill(join(staging, "spill"));
  try {
    const builder = new IndexBuilder(
      input.meta,
      {
        indexVersion,
        builtAt: values["built-at"] ?? new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
        gitSha: gitSha(),
        snapshot: values.snapshot,
        evalQueries,
        ...(ltr === undefined ? {} : { ltr }),
        ...(values.boost === undefined ? {} : { boost: Number(values.boost) }),
      },
      new DiskSink(staging),
      spill,
    );
    let n = 0;
    for await (const d of input.docs()) {
      builder.add(d);
      if (++n % 100_000 === 0) console.log(`  ${n} docs analysed, ${seconds(t1)}`);
    }
    const { manifest, report } = builder.finish(input);
    const peakRssBytes = process.resourceUsage().maxRSS * 1024;
    console.log(
      `built ${report.files} files in ${seconds(t1)}, ` +
        `peak memory ${(peakRssBytes / 2 ** 30).toFixed(2)} GB`,
    );

    const versionDir = join(outDir, `idx/v${indexVersion}`);
    await rm(versionDir, { recursive: true, force: true });
    await mkdir(join(outDir, "idx"), { recursive: true });
    await rename(join(staging, `idx/v${indexVersion}`), versionDir);
    await writeFile(join(outDir, paths.manifest), `${JSON.stringify(manifest, null, 1)}\n`);
    await writeFile(
      join(inDir, "build-report.json"),
      `${JSON.stringify({ ...report, peakRssBytes }, null, 1)}\n`,
    );
    printReport(outDir, report);
  } finally {
    spill.close();
    await rm(staging, { recursive: true, force: true });
  }
}

function printReport(outDir: string, report: BuildReport): void {
  const mb = (n: number): string => `${(n / 2 ** 20).toFixed(1)} MB`;
  console.log(`wrote ${outDir} (${mb(report.bytes)})`);
  for (const [dir, n] of Object.entries(report.bytesByDir))
    console.log(`  ${dir.padEnd(8)} ${mb(n)}`);
  const l = report.lexical;
  console.log(
    `lexical: ${l.nTerms} terms, ${l.nPostings} postings (${l.nPruned} pruned), ` +
      `${l.nPacks} packs (p50 ${l.packBytes.p50} B, p99 ${l.packBytes.p99} B, max ${l.packBytes.max} B), ` +
      `${l.nTailFiles} tail files`,
  );
  if (report.ltr !== null) {
    console.log(
      `ltr: ${report.ltr.trees} trees, parity max |Δ| ` +
        `${report.ltr.parityMaxDelta.toExponential(2)} over ${report.ltr.parityRows} rows`,
    );
  }
  console.log(
    `graph: ${report.graphEdges} edges; idmap: ${report.idmap.keys} keys ` +
      `(${report.idmap.duplicates} duplicates); largest file ${report.largestFile.path} ` +
      `${mb(report.largestFile.bytes)}`,
  );
}

main().catch((e: unknown) => {
  console.error(e instanceof GateError ? e.message : e);
  process.exitCode = 1;
});
