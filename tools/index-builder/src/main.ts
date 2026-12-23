/**
 * CLI: build the static index from the pipeline output.
 *
 *   pnpm --filter @rpde/index-builder build-index -- \
 *     [--in ../../out/sample] [--out ../../out/sample/site] [--index-version 1] \
 *     [--built-at 2026-12-23T00:00:00Z] [--snapshot litsearch+openalex-sample]
 *
 * Writes `{out}/idx/v{N}/…` and `{out}/idx/manifest.json`, then a build report. Exits non-zero
 * when any gate fails; nothing is written in that case.
 */
import { execFileSync } from "node:child_process";
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { paths } from "@rpde/index-format";
import { buildIndex, type EvalQuery, GateError } from "./build.js";
import { loadSample } from "./load.js";

const REPO = resolve(import.meta.dirname, "../../..");

function gitSha(): string {
  try {
    return execFileSync("git", ["rev-parse", "HEAD"], { cwd: REPO, encoding: "utf8" }).trim();
  } catch {
    return "unknown";
  }
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      in: { type: "string", default: join(REPO, "out/sample") },
      out: { type: "string", default: join(REPO, "out/sample/site") },
      "index-version": { type: "string", default: "1" },
      "built-at": { type: "string" },
      snapshot: { type: "string", default: "litsearch+openalex-sample" },
    },
  });
  const inDir = resolve(values.in);
  const outDir = resolve(values.out);
  const indexVersion = Number(values["index-version"]);
  if (!Number.isInteger(indexVersion) || indexVersion < 1) throw new Error("bad --index-version");

  const t0 = performance.now();
  const input = await loadSample(inDir);
  const evalQueries = JSON.parse(
    await readFile(join(inDir, "litsearch-queries.json"), "utf8"),
  ) as EvalQuery[];
  console.log(
    `loaded ${input.docs.length} docs in ${((performance.now() - t0) / 1e3).toFixed(1)} s`,
  );

  const t1 = performance.now();
  const { files, manifest, report } = buildIndex(input, {
    indexVersion,
    builtAt: values["built-at"] ?? new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
    gitSha: gitSha(),
    snapshot: values.snapshot,
    evalQueries,
  });
  console.log(`built ${report.files} files in ${((performance.now() - t1) / 1e3).toFixed(1)} s`);

  const versionDir = join(outDir, `idx/v${indexVersion}`);
  await rm(versionDir, { recursive: true, force: true });
  const dirs = new Set(files.map((f) => dirname(join(outDir, f.path))));
  for (const d of dirs) await mkdir(d, { recursive: true });
  for (const f of files) await writeFile(join(outDir, f.path), f.bytes);
  await writeFile(join(outDir, paths.manifest), `${JSON.stringify(manifest, null, 1)}\n`);
  await writeFile(join(inDir, "build-report.json"), `${JSON.stringify(report, null, 1)}\n`);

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
