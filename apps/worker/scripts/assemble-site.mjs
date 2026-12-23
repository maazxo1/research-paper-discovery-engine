// Assembles the deployable static site: the web app build (apps/worker/public) plus a built
// index (default out/sample/site/idx and manifest). Usage, from apps/worker:
//   node scripts/assemble-site.mjs [--index ../../out/sample/site] [--out .deploy-site]
// then: npx wrangler deploy --assets .deploy-site
import { cpSync, existsSync, readdirSync, rmSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  options: {
    index: { type: "string", default: "../../out/sample/site" },
    out: { type: "string", default: ".deploy-site" },
  },
});
const app = resolve("public");
const index = resolve(values.index);
const out = resolve(values.out);
if (!existsSync(join(app, "index.html")))
  throw new Error("build the web app first: pnpm --filter @rpde/web build");
if (!existsSync(join(index, "idx/manifest.json"))) throw new Error(`no built index at ${index}`);

rmSync(out, { recursive: true, force: true });
for (const p of readdirSync(app)) cpSync(join(app, p), join(out, p), { recursive: true });
cpSync(join(index, "idx"), join(out, "idx"), { recursive: true });

// Workers Static Assets limits (Free): 20,000 files, 25 MiB per file (we gate at 20 MiB).
let files = 0;
let bytes = 0;
let largest = { path: "", size: 0 };
const walk = (dir) => {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    const s = statSync(p);
    if (s.isDirectory()) walk(p);
    else {
      files++;
      bytes += s.size;
      if (s.size > largest.size) largest = { path: relative(out, p), size: s.size };
    }
  }
};
walk(out);
if (files > 19_000) throw new Error(`${files} files: over the 19k gate (limit 20k)`);
if (largest.size > 20 * 1024 * 1024) throw new Error(`${largest.path} is over 20 MiB`);
console.log(
  `assembled ${out}: ${files} files, ${(bytes / 2 ** 20).toFixed(1)} MiB, largest ${largest.path} ${(largest.size / 2 ** 20).toFixed(2)} MiB`,
);
