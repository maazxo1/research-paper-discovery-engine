/**
 * Checks a deployed site from outside: the expected index is live, search answers from it, and
 * the vector side works, and the Worker's start-up searches completed. Run after every deploy; the weekly merge only clears its queue of new
 * papers when this passes.
 *
 *   tsx src/smoke.ts --base https://rpde.<account>.workers.dev --index-version 7
 */
import { parseArgs } from "node:util";

const QUERIES = ["graph neural networks", "how to reduce hallucination in language models"];
/** A deploy reaches every location within a minute or so. */
const ATTEMPTS = 8;
const PAUSE_MS = 15_000;

type Json = Record<string, unknown>;

async function json(url: string): Promise<Json> {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${r.status} ${new URL(url).pathname}`);
  return (await r.json()) as Json;
}

async function check(base: string, version: number): Promise<void> {
  const manifest = await json(`${base}/idx/manifest.json`);
  if (manifest.index_version !== version) {
    throw new Error(`index v${manifest.index_version} is live, not v${version}`);
  }
  // A failed warm-up is only logged, and is otherwise noticed as CPU over the limit (ADR-053).
  const health = await json(`${base}/v1/health`);
  if (!(Number(health.start_up_searches) > 0)) throw new Error("the start-up searches failed");
  for (const q of QUERIES) {
    const r = await json(`${base}/v1/search?q=${encodeURIComponent(q)}`);
    const n = Array.isArray(r.results) ? r.results.length : 0;
    if (r.index_version !== version) throw new Error(`"${q}" was answered by v${r.index_version}`);
    if (n < 10) throw new Error(`"${q}" found ${n} papers`);
    const degraded = Array.isArray(r.degraded) ? r.degraded : [];
    if (degraded.includes("dense")) throw new Error(`"${q}": vector search is off`);
  }
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: { base: { type: "string" }, "index-version": { type: "string" } },
  });
  const version = Number(values["index-version"]);
  if (!values.base || !Number.isInteger(version)) {
    throw new Error("--base and --index-version are required");
  }
  for (let i = 1; ; i++) {
    try {
      await check(values.base, version);
      console.log(`index v${version} is live and answering`);
      return;
    } catch (e) {
      console.error(`attempt ${i}: ${e instanceof Error ? e.message : String(e)}`);
      if (i === ATTEMPTS) throw e;
      await new Promise((r) => setTimeout(r, PAUSE_MS));
    }
  }
}

main().catch(() => process.exit(1));
