/**
 * Runs one Deep Search through the web app's own code and prints what a visitor would get, with
 * the time of each step and the index files read (doc 16 §5). About 115–225 neurons a run.
 *
 *   pnpm --filter @rpde/web deep --base http://127.0.0.1:8791 "your question"
 */
import { parseArgs } from "node:util";
import type { AssetSource } from "@rpde/index-access";
import { browserSearchApi } from "../src/lib/browser-search.js";
import { httpDeepApi } from "../src/lib/deep-api.js";
import { gradeLabel, progressText, runDeepSearch } from "../src/lib/deep-search.js";
import { browserIndexSource, createIndexClient } from "../src/lib/index-client.js";

const { values, positionals } = parseArgs({
  options: { base: { type: "string" } },
  allowPositionals: true,
});
const question = positionals.join(" ");
if (!values.base || question === "") throw new Error("usage: deep --base <url> <question>");
const base = values.base.replace(/\/$/, "");
const call = (path: string, init?: RequestInit) => fetch(base + path, init);

/** Bytes per kind of file; each file once, as the browser's HTTP cache would. */
const files = new Map<string, Promise<Uint8Array | null>>();
const bytes = new Map<string, number>();
const http = browserIndexSource(base);
const source: AssetSource = {
  get: (path) => {
    let f = files.get(path);
    if (f === undefined) {
      f = http.get(path).then((b) => {
        const kind = path.split("/").at(-2) ?? path;
        bytes.set(kind, (bytes.get(kind) ?? 0) + (b?.byteLength ?? 0));
        return b;
      });
      files.set(path, f);
    }
    return f;
  },
};

const getClient = createIndexClient(source);
const search = browserSearchApi({
  getClient,
  fetch: (input, init) => call(String(input), init),
  fallback: () => Promise.reject(new Error("search in the browser failed")),
});
const t0 = performance.now();
let shown = "";
const r = await runDeepSearch(
  question,
  { api: httpDeepApi(call), search, getClient },
  new AbortController().signal,
  (s) => {
    const line = `${s.step} ${s.round}`;
    if (line === shown) return;
    shown = line;
    console.log(
      `${((performance.now() - t0) / 1000).toFixed(1).padStart(5)} s  ${progressText(s)}`,
    );
  },
);
console.log(`\nAlso searched: ${r.queries.join(" | ")}`);
for (const n of r.notes) console.log(`Note: ${n}`);
for (const { hit, score, reason } of r.rows.slice(0, 15)) {
  console.log(
    `${String(hit.rank).padStart(2)}. [${score?.toFixed(2) ?? "-"} ${gradeLabel(score) ?? "not graded"}] ${hit.paper?.title}`,
  );
  if (reason !== null) console.log(`      ${reason}`);
}
const mb = [...bytes].map(([k, b]) => `${k} ${(b / 1e6).toFixed(1)}`).join(", ");
const total = [...bytes.values()].reduce((a, b) => a + b, 0) / 1e6;
console.log(
  `\n${r.dropped} left out as unrelated. ${files.size} files, ${total.toFixed(1)} MB (${mb})`,
);
