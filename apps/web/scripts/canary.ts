/**
 * The daily check of the live site: 20 fixed searches through the web app's own search module
 * (`browserSearchApi`), so it uses the same files and requests as a visitor's browser.
 * Exits 1 when something is wrong, and writes a report for the issue (doc 09 §4).
 *
 *   pnpm --filter @rpde/web canary --base https://rpde.<account>.workers.dev [--out report.md]
 *
 * Cost: at most 20 query embeddings (about 1 neuron).
 */
import { writeFile } from "node:fs/promises";
import { parseArgs } from "node:util";
import { browserSearchApi } from "../src/lib/browser-search.js";
import { displayOrder } from "../src/lib/display-order.js";
import { browserIndexSource, createIndexClient } from "../src/lib/index-client.js";
import { refine, rerankItems } from "../src/lib/rerank.js";
import { runSearch } from "../src/lib/search-query.js";
import {
  CASES,
  type CanaryCase,
  type CanaryResult,
  found,
  problems,
  rankOf,
} from "./canary-cases.js";

const RETRY_AFTER_MS = 5000;
/** Enough to survive one slow reranker call, at about one neuron each. */
const RERANK_TRIES = 3;
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

async function main(): Promise<void> {
  const { values } = parseArgs({ options: { base: { type: "string" }, out: { type: "string" } } });
  if (!values.base) throw new Error("--base is required");
  const base = values.base.replace(/\/$/, "");

  const getClient = createIndexClient(browserIndexSource(base));
  const api = browserSearchApi({
    getClient,
    fetch: (input, init) => fetch(base + String(input), init),
    // The fallback would hide that the visitor's own search is broken.
    fallback: () => Promise.reject(new Error("search in the browser failed")),
  });
  const once = async (c: CanaryCase): Promise<CanaryResult> => {
    const t0 = performance.now();
    try {
      const r = await runSearch(api, getClient, { q: c.q });
      return {
        case: c,
        titles: displayOrder(r.hits, null, { q: c.q }).map((h) => h.paper?.title ?? ""),
        degraded: r.response.degraded,
        ms: performance.now() - t0,
        error: null,
      };
    } catch (e) {
      return { case: c, titles: [], degraded: [], ms: performance.now() - t0, error: message(e) };
    }
  };

  const rerankOnce = async (q: string): Promise<boolean> => {
    const { response, hits } = await runSearch(api, getClient, { q });
    const items = rerankItems(response.rerank_docs ?? [], hits);
    if (response.rerank_token === undefined || items === null) return false;
    const order = await refine(response.rerank_token, items, undefined, (input, init) =>
      fetch(base + input, init),
    );
    return order !== null;
  };

  const results: CanaryResult[] = [];
  for (const c of CASES) {
    let r = await once(c);
    if (r.error !== null) {
      await new Promise((done) => setTimeout(done, RETRY_AFTER_MS));
      r = await once(c);
    }
    results.push(r);
    console.log(
      `${found(r) ? "ok  " : "MISS"} #${rankOf(r) ?? "-"} ${Math.round(r.ms)} ms  ${c.q}` +
        `${r.degraded.length > 0 ? ` [${r.degraded.join(", ")}]` : ""}${r.error ? ` (${r.error})` : ""}`,
    );
  }

  // Known searches may be answered from the two-day vector cache. This one cannot be.
  const today = new Date().toISOString().slice(0, 10);
  const fresh = await runSearch(api, getClient, { q: `language models ${today}` }).catch(
    () => null,
  );
  const embedded = fresh !== null && !fresh.response.degraded.some((d) => d.startsWith("dense"));
  let reranked = false;
  for (const c of CASES.slice(0, RERANK_TRIES)) {
    if (reranked) break;
    reranked = await rerankOnce(c.q).catch(() => false);
  }
  console.log(
    `models: embedding ${embedded ? "ok" : "FAILED"}, reranking ${reranked ? "ok" : "FAILED"}`,
  );

  let collectedTo: string | null = null;
  const bad: string[] = [];
  try {
    const res = await fetch(`${base}/v1/health`, { cache: "no-store" });
    if (!res.ok) throw new Error(`status ${res.status}`);
    collectedTo =
      ((await res.json()) as { delta_collected_to?: string | null }).delta_collected_to ?? null;
  } catch (e) {
    bad.push(`the health endpoint failed: ${message(e)}`);
  }
  bad.push(...problems(results, collectedTo, Date.now(), { embedded, reranked }));

  const summary = `${results.filter(found).length} of ${results.length} searches found their paper.`;
  const report = [
    ...(bad.length === 0 ? ["The site is healthy."] : bad.map((b) => `- ${b}`)),
    "",
    summary,
    "",
  ].join("\n");
  if (values.out) await writeFile(values.out, report);
  console.log(`\n${report}`);
  if (bad.length > 0) process.exitCode = 1;
}

main().catch((e: unknown) => {
  console.error(e);
  process.exit(1);
});
