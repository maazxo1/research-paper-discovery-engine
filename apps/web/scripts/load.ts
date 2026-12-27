/**
 * Load test (ADR-060): searches start at a fixed rate, whatever the server does, through the
 * web app's own search module. Each visit opens the index anew and makes a few searches.
 * Reranking is left out, so the AI allowance is spent only on query vectors.
 *
 *   pnpm --filter @rpde/web load --base http://127.0.0.1:8804 --in ../../out/full \
 *     [--rate 2] [--seconds 600] [--visit 3] [--out ../../docs/results/load-local.json]
 *
 * `--files <site dir>` reads the index from disk and sends only the server requests: from one
 * home connection the downloads would fill the line and hide the server.
 *
 * One address may send 300 requests a minute and a search takes two, so 2 a second is the most
 * one computer can test. The live site needs the owner's yes first.
 */
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { loadProbeQueries } from "@rpde/eval-runner/queries";
import { browserSearchApi } from "../src/lib/browser-search.js";
import { browserIndexSource, createIndexClient } from "../src/lib/index-client.js";
import { runSearch } from "../src/lib/search-query.js";
import { type Shot, schedule, summarise } from "./load-stats.js";

const { values } = parseArgs({
  options: {
    base: { type: "string" },
    in: { type: "string", default: "../../out/full" },
    rate: { type: "string", default: "2" },
    seconds: { type: "string", default: "600" },
    visit: { type: "string", default: "3" },
    out: { type: "string" },
    files: { type: "string" },
  },
});
if (!values.base) throw new Error("--base is required");
const base = values.base.replace(/\/$/, "");
const rate = Number(values.rate);
const visit = Number(values.visit);
const starts = schedule(rate, Number(values.seconds));
const queries = await loadProbeQueries(resolve(values.in), starts.length);
if (queries.length === 0) throw new Error("no queries");

const files = values.files === undefined ? null : resolve(values.files);
const source =
  files === null
    ? browserIndexSource(base)
    : { get: async (path: string) => new Uint8Array(await readFile(join(files, path))) };
let getClient = createIndexClient(source);
const t0 = performance.now();
const now = () => performance.now() - t0;

async function search(i: number, due: number): Promise<Shot> {
  const first = i % visit === 0;
  if (first) getClient = createIndexClient(source);
  const client = getClient;
  const calls: { path: string; ok: boolean; ms: number }[] = [];
  const api = browserSearchApi({
    getClient: client,
    fetch: async (input, init) => {
      const at = performance.now();
      const path = new URL(String(input), base).pathname;
      try {
        const res = await fetch(base + String(input), init);
        calls.push({ path, ok: res.ok, ms: performance.now() - at });
        return res;
      } catch (e) {
        calls.push({ path, ok: false, ms: performance.now() - at });
        throw e;
      }
    },
    // The page would try GET /v1/search; here that counts as a failure.
    fallback: () => Promise.reject(new Error("the search in the browser failed")),
  });
  const shot = (error: string | null, degraded: readonly string[]): Shot => ({
    due,
    end: now(),
    first,
    error,
    degraded,
    calls,
  });
  try {
    const { response } = await runSearch(api, client, { q: queries[i % queries.length]?.q ?? "" });
    return shot(null, response.degraded);
  } catch (e) {
    return shot(e instanceof Error ? e.message : String(e), []);
  }
}

const running: Promise<Shot>[] = [];
for (const [i, due] of starts.entries()) {
  const wait = due - now();
  if (wait > 0) await new Promise((r) => setTimeout(r, wait));
  running.push(search(i, due));
  if (i > 0 && i % (rate * 60) === 0) console.log(`${i} of ${starts.length} sent`);
}
const shots = await Promise.all(running);
const report = {
  base: base.includes("127.0.0.1") ? "local" : "live",
  index_files: files === null ? "downloaded" : "read from disk",
  when: new Date().toISOString(),
  rate,
  seconds: Number(values.seconds),
  visit,
  ...summarise(shots),
  errors: [...new Set(shots.flatMap((s) => (s.error === null ? [] : [s.error])))].slice(0, 5),
};
console.log(JSON.stringify(report, null, 1));
if (values.out) await writeFile(values.out, `${JSON.stringify(report, null, 1)}\n`);
process.exitCode = report.broken.length === 0 ? 0 : 1;
