/**
 * Rehearses the demo (docs/17-demo-script.md) on the live site in a real browser: every search
 * must show its paper, and every page must open. Saves the backup for a demo without internet:
 * one screenshot per step and a video of the whole walk, in out/demo (gitignored: the pages
 * contain publishers' abstracts).
 *
 *   pnpm --filter @rpde/web demo [--base https://…] [--out ../../out/demo]
 *
 * Run it on the morning of the demo. Cost: six reranks and at most six query embeddings.
 */
import { mkdir, rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { chromium, type Page } from "@playwright/test";

const LIVE = "https://rpde.maazmalikmm7.workers.dev";

type Step =
  | { readonly name: string; readonly q: string; readonly title: string; readonly within: number }
  | { readonly name: string; readonly path: string; readonly text: string };

/** In the order of the script. `within` is the lowest position the script's words still fit. */
export const STEPS: readonly Step[] = [
  { name: "title", q: "Attention Is All You Need", title: "Attention Is All You Need", within: 1 },
  { name: "paper", path: "/p/arxiv:1706.03762", text: "Similar papers" },
  { name: "map", path: "/graph/arxiv:1706.03762", text: "Attention Is All You Need" },
  {
    name: "meaning",
    q: "neural networks forget old tasks when trained on new ones",
    title: "Overcoming catastrophic forgetting in neural networks",
    within: 5,
  },
  {
    name: "details",
    path: "/search?q=neural+networks+forget+old+tasks+when+trained+on+new+ones&explain=true",
    text: "meaning #",
  },
  {
    name: "author",
    q: "Kipf graph convolutional semi-supervised",
    title: "Semi-Supervised Classification with Graph Convolutional Networks",
    within: 1,
  },
  {
    name: "question",
    q: "how does language model loss depend on model size, data and compute",
    title: "Scaling Laws for Neural Language Models",
    within: 3,
  },
  {
    name: "database",
    q: "learned index structures database",
    title: "The Case for Learned Index Structures",
    within: 3,
  },
  {
    name: "operators",
    q: "author:hinton year:2014..2017 distillation",
    title: "Distilling the Knowledge in a Neural Network",
    within: 3,
  },
  { name: "retracted", path: "/p/doi:10.1002/jgt.22177", text: "has been retracted" },
];

const norm = (s: string): string =>
  s
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();

async function search(page: Page, step: Extract<Step, { q: string }>): Promise<string | null> {
  const box = page.getByLabel(/Search papers, or paste a DOI/).first();
  await box.fill(step.q);
  const reranked = page
    .waitForResponse((r) => r.url().includes("/v1/search/rerank"), { timeout: 8000 })
    .catch(() => null);
  const t0 = performance.now();
  await box.press("Enter");
  await page.waitForFunction(
    (q) =>
      new URL(location.href).searchParams.get("q")?.includes(q) === true &&
      document.querySelector("main li h2 a") !== null &&
      document.querySelector("main [aria-busy=true]") === null &&
      !(document.querySelector("main")?.textContent ?? "").includes("while meaning-based"),
    step.q,
    { polling: 50, timeout: 30_000 },
  );
  const ms = Math.round(performance.now() - t0);
  const order = await reranked;
  await page.waitForTimeout(700); // the new order is on screen
  // Each title starts with its rank, for screen readers only.
  const titles = (await page.locator("main li h2 a").allInnerTexts()).map((t) =>
    t.replace(/^\s*\d+\.\s*/, ""),
  );
  const at = titles.findIndex((t) => norm(t) === norm(step.title)) + 1;
  const ok = at > 0 && at <= step.within;
  console.log(
    `${ok ? "ok  " : "MISS"} ${step.name}: "${step.title}" at ${at || "no position"}` +
      ` (needs ${step.within}), ${ms} ms${order === null ? ", not reranked" : ""}`,
  );
  return ok ? null : step.name;
}

async function open(page: Page, step: Extract<Step, { path: string }>, base: string) {
  await page.goto(base + step.path);
  const ok = await page
    .getByText(step.text)
    .first()
    .waitFor({ timeout: 15_000 })
    .then(() => true)
    .catch(() => false);
  await page.waitForTimeout(700);
  console.log(`${ok ? "ok  " : "MISS"} ${step.name}: ${step.path}`);
  return ok ? null : step.name;
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      base: { type: "string", default: LIVE },
      out: { type: "string", default: "../../out/demo" },
    },
  });
  const base = values.base.replace(/\/$/, "");
  const out = resolve(values.out);
  await rm(out, { recursive: true, force: true });
  await mkdir(out, { recursive: true });

  const size = { width: 1366, height: 768 };
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: size, recordVideo: { dir: out, size } });
  const page = await context.newPage();
  const missed: string[] = [];
  await page.goto(base);
  await page.waitForLoadState("networkidle");
  for (const [i, step] of STEPS.entries()) {
    const miss = "q" in step ? await search(page, step) : await open(page, step, base);
    if (miss !== null) missed.push(miss);
    await page.screenshot({ path: join(out, `${i + 1}-${step.name}.png`) });
  }
  const video = page.video();
  await context.close();
  await video?.saveAs(join(out, "demo.webm"));
  await video?.delete();
  await browser.close();
  console.log(
    missed.length === 0 ? `ready; backup in ${out}` : `not ready: ${missed.join(", ")} failed`,
  );
  process.exitCode = missed.length === 0 ? 0 : 1;
}

main().catch((e: unknown) => {
  console.error(e);
  process.exitCode = 1;
});
