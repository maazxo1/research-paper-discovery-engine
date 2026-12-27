// Assembles the deployable static site: the web app build (apps/worker/public) plus a built
// index (default out/sample/site/idx and manifest). Usage, from apps/worker:
//   node scripts/assemble-site.mjs [--index ../../out/sample/site] [--out .deploy-site]
// `pnpm deploy:site` runs this, deploys the result and tests the live site.
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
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

// Index files are served as immutable per version (public/_headers, ADR-031): browsers never
// revalidate them. So one index_version must always mean the same bytes. The ledger records
// the sha256_tree of every version ever assembled for deployment; a rebuild with different
// bytes must get a new --index-version.
const LEDGER = resolve("deployed-index.json");
const manifest = JSON.parse(readFileSync(join(index, "idx/manifest.json"), "utf8"));
const ledger = existsSync(LEDGER) ? JSON.parse(readFileSync(LEDGER, "utf8")) : {};
const version = String(manifest.index_version);
const tree = manifest.files.sha256_tree;
if (ledger[version] !== undefined && ledger[version] !== tree) {
  throw new Error(
    `index v${version} was already assembled with different bytes (${ledger[version]}); ` +
      `browsers cache it forever: rebuild with a new --index-version`,
  );
}
if (ledger[version] === undefined) {
  ledger[version] = tree;
  writeFileSync(LEDGER, `${JSON.stringify(ledger, null, 2)}\n`);
  console.log(`ledger: recorded index v${version} (commit deployed-index.json)`);
}

// Bundle retention. A deploy replaces every asset, so a page loaded from the previous HTML
// would ask for hashed bundles that no longer exist; the SPA fallback then answers with HTML
// and the app cannot start. So each deploy also carries the hashed /app files of the last
// RETAIN builds (names never collide). The history lives in .app-history/ (gitignored); the
// previously assembled site is harvested first, so the bundle live now is always kept.
const RETAIN = 2;
const HISTORY = resolve(".app-history");
const harvest = (appDir) => {
  if (!existsSync(appDir)) return;
  const entry = readdirSync(appDir).find((f) => /^index-.*\.js$/.test(f));
  if (entry === undefined) return;
  const dest = join(HISTORY, entry.replace(/\.js$/, ""));
  if (!existsSync(dest)) cpSync(appDir, dest, { recursive: true });
};
harvest(join(out, "app"));
const builds = existsSync(HISTORY)
  ? readdirSync(HISTORY)
      .map((name) => ({ name, at: statSync(join(HISTORY, name)).mtimeMs }))
      .sort((a, b) => b.at - a.at)
  : [];
const currentEntry = readdirSync(join(app, "app")).find((f) => /^index-.*\.js$/.test(f));
const previous = builds.filter((b) => `${b.name}.js` !== currentEntry).slice(0, RETAIN);
for (const old of builds.slice(RETAIN + 1)) rmSync(join(HISTORY, old.name), { recursive: true });

rmSync(out, { recursive: true, force: true });
for (const p of readdirSync(app)) cpSync(join(app, p), join(out, p), { recursive: true });
let retained = 0;
for (const b of previous) {
  for (const f of readdirSync(join(HISTORY, b.name))) {
    const dest = join(out, "app", f);
    if (!existsSync(dest)) {
      cpSync(join(HISTORY, b.name, f), dest);
      retained++;
    }
  }
}
harvest(join(out, "app"));
if (previous.length > 0) {
  console.log(`retained ${retained} files from ${previous.length} previous app build(s)`);
}
cpSync(join(index, "idx"), join(out, "idx"), { recursive: true });

// The files every isolate needs, packed into the Worker so that it reads them while it starts
// (ADR-052). deploy.mjs puts the generated module in the place of src/bundled-index.ts.
const PACK = resolve(".deploy-index");
rmSync(PACK, { recursive: true, force: true });
mkdirSync(PACK);
const packed = [
  "idx/manifest.json",
  `idx/v${version}/feat/core.bin`,
  `idx/v${version}/model/ltr.bin`,
]
  .filter((p) => existsSync(join(index, p)))
  .map((path, i) => ({ path, name: `f${i}` }));
for (const { path, name } of packed) cpSync(join(index, path), join(PACK, `${name}.bin`));
writeFileSync(
  join(PACK, "bundle.mjs"),
  `${packed.map(({ name }) => `import ${name} from "./${name}.bin";`).join("\n")}\n` +
    `export const BUNDLED = { ${packed.map(({ path, name }) => `${JSON.stringify(path)}: ${name}`).join(", ")} };\n`,
);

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
