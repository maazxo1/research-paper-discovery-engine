/**
 * Warms the edge cache for a deployed index: one GET per index file through the public
 * static-asset URLs (free and unmetered on Workers; they never run the Worker). The first
 * read of a file from asset storage costs ~400 ms, later ones 5–10 ms (spike 02).
 *
 *   tsx src/warm.ts --base https://rpde.<account>.workers.dev [--site out/sample/site]
 */
import { readdir } from "node:fs/promises";
import { join, relative, resolve } from "node:path";
import { parseArgs } from "node:util";

const REPO = resolve(import.meta.dirname, "../../..");

async function files(dir: string): Promise<string[]> {
  const out: string[] = [];
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) out.push(...(await files(p)));
    else out.push(p);
  }
  return out;
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      base: { type: "string" },
      site: { type: "string", default: join(REPO, "out/sample/site") },
      concurrency: { type: "string", default: "16" },
    },
  });
  if (!values.base) throw new Error("--base is required");
  const site = resolve(values.site);
  const paths = (await files(join(site, "idx"))).map((p) => relative(site, p).replace(/\\/g, "/"));
  const t0 = performance.now();
  let next = 0;
  let failed = 0;
  const workers = Array.from({ length: Number(values.concurrency) }, async () => {
    while (next < paths.length) {
      const p = paths[next++] as string;
      const r = await fetch(`${values.base}/${p}`);
      await r.arrayBuffer();
      if (!r.ok) {
        failed++;
        console.error(`${r.status} ${p}`);
      }
    }
  });
  await Promise.all(workers);
  console.log(
    `warmed ${paths.length - failed}/${paths.length} files in ${((performance.now() - t0) / 1e3).toFixed(1)} s`,
  );
  if (failed > 0) process.exit(1);
}

main().catch((e: unknown) => {
  console.error(e);
  process.exit(1);
});
