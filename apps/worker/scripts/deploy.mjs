// The one way to deploy (doc 09 §4). From apps/worker:
//   pnpm deploy:site --index ../../out/full/site [--message "why"] [--base https://…]
// Assembles the site, deploys it, tests real searches on the live site, and goes back to the
// version that was live before if they fail. Build the web app first; apply D1 migrations first.
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  options: {
    index: { type: "string" },
    message: { type: "string", default: "" },
    base: { type: "string", default: "https://rpde.maazmalikmm7.workers.dev" },
  },
});
if (!values.index) throw new Error("--index is required: the built index to serve");

/** Runs a command without a shell; returns its output when `capture` is set. */
function run(cmd, args, { capture = false } = {}) {
  const r = spawnSync(cmd, args, {
    encoding: "utf8",
    stdio: capture ? ["ignore", "pipe", "inherit"] : "inherit",
  });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error(`${args.slice(0, 3).join(" ")}: exit ${r.status}`);
  return r.stdout ?? "";
}
const node = (script, args, opts) => run(process.execPath, [script, ...args], opts);
const WRANGLER = resolve("node_modules/wrangler/bin/wrangler.js");
const TSX = resolve("node_modules/tsx/dist/cli.mjs");

node("scripts/assemble-site.mjs", ["--index", values.index]);
const manifest = JSON.parse(readFileSync(join(".deploy-site", "idx/manifest.json"), "utf8"));
const status = JSON.parse(node(WRANGLER, ["deployments", "status", "--json"], { capture: true }));
const before = status.versions?.find((v) => v.percentage === 100)?.version_id;
if (!before) throw new Error("the live version is unknown, so a rollback would be impossible");
console.log(`live now: ${before}`);

const message = values.message ? ["--message", values.message] : [];
const pack = ["--alias", "#bundled-index:./.deploy-index/bundle.mjs"];
node(WRANGLER, ["deploy", "--assets", ".deploy-site", ...pack, ...message]);
try {
  const smoke = resolve("../../tools/eval-runner/src/smoke.ts");
  node(TSX, [smoke, "--base", values.base, "--index-version", String(manifest.index_version)]);
} catch (e) {
  console.error(`the live site failed its test (${e.message}); going back to ${before}`);
  node(WRANGLER, ["rollback", before, "--message", "smoke test failed", "--yes"]);
  process.exit(1);
}
console.log(`deployed index v${manifest.index_version}. To undo: npx wrangler rollback ${before}`);
