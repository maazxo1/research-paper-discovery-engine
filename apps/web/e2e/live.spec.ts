import { type CDPSession, expect, type Page, test } from "@playwright/test";

/**
 * ADR-031 gate, measured in a real browser against the deployed site:
 * - first search on a simulated 4G connection ≤ 1.5 s (fresh browser cache, home page loaded)
 * - repeat search ≤ 400 ms
 * - no frame spends over 50 ms in script while searching, with the CPU slowed 4× (a
 *   mid-range phone); rendering time per frame is reported alongside, not gated
 * Numbers are attached to the test report; docs/results/split-search-live.md records a run.
 */

/** Chrome DevTools "4G"-like profile: 20 Mbit/s down, 5 Mbit/s up, 70 ms RTT. */
const FOUR_G = { latency: 70, downloadThroughput: (20e6 / 8) | 0, uploadThroughput: (5e6 / 8) | 0 };

const QUERIES = [
  "contrastive learning for sentence embeddings",
  "graph neural networks for molecule property prediction",
  "retrieval augmented generation for question answering",
  "efficient attention for long documents",
  "reinforcement learning from human feedback",
];

/** Echo the page's warnings and errors (e.g. a fallback to the server search). */
function echoConsole(page: Page): void {
  page.on("console", (m) => {
    if (m.type() === "warning" || m.type() === "error")
      console.log(`[page ${m.type()}] ${m.text()}`);
  });
  page.on("pageerror", (e) => console.log(`[page error] ${e.message}`));
}

async function throttle(page: Page, cpu = 1): Promise<CDPSession> {
  echoConsole(page);
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Network.enable");
  await cdp.send("Network.emulateNetworkConditions", { offline: false, ...FOUR_G });
  if (cpu > 1) await cdp.send("Emulation.setCPUThrottlingRate", { rate: cpu });
  return cdp;
}

/** Submits a search from the box and returns ms until the first result is visible. */
async function timedSearch(page: Page, q: string): Promise<number> {
  const box = page.getByLabel(/Search papers, or paste a DOI/).first();
  await box.fill(q);
  const ranked = page.waitForResponse(
    (r) => r.url().includes("/v1/search/rank") && r.request().method() === "POST",
    { timeout: 30_000 },
  );
  const t0 = Date.now();
  await box.press("Enter");
  await ranked;
  await firstResultShown(page);
  return Date.now() - t0;
}

/**
 * Waits until the final answer's first result is on screen. Deliberately a cheap DOM check:
 * Playwright's role locators compute accessible names over the whole page on the main thread,
 * which with a throttled CPU creates long tasks of its own and would be measured as the app's.
 * Keyword-only early answers carry a "refining" note; placeholders have no link yet.
 */
async function firstResultShown(page: Page): Promise<void> {
  await page.waitForFunction(
    () =>
      document.querySelector("main li h2 a") !== null &&
      !(document.querySelector("main")?.textContent ?? "").includes(
        "while meaning-based matching finishes",
      ),
    null,
    { polling: 50, timeout: 30_000 },
  );
}

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)] as number;

test("first and repeat search on 4G", async ({ browser }) => {
  const first: number[] = [];
  const repeat: number[] = [];
  for (const q of QUERIES) {
    const context = await browser.newContext(); // fresh HTTP cache per query
    const page = await context.newPage();
    await throttle(page);
    await page.goto("/");
    await page.waitForLoadState("networkidle"); // idle prefetch of manifest + centroids done
    first.push(await timedSearch(page, q));
    await page.goto("/");
    repeat.push(await timedSearch(page, q));
    await context.close();
  }
  test
    .info()
    .annotations.push(
      { type: "first_ms", description: first.join(",") },
      { type: "repeat_ms", description: repeat.join(",") },
    );
  console.log(`first search ms: ${first.join(", ")} (median ${median(first)})`);
  console.log(`repeat search ms: ${repeat.join(", ")} (median ${median(repeat)})`);
  expect(median(first)).toBeLessThanOrEqual(1500);
  expect(median(repeat)).toBeLessThanOrEqual(400);
});

/** One slow frame from the Long Animation Frames API: where its time went. */
interface SlowFrame {
  readonly duration: number;
  /** Script time in the frame, by source (event handlers, timers, promise callbacks). */
  readonly scriptMs: number;
  /** Style and layout forced synchronously by script (part of `scriptMs`). */
  readonly forcedLayoutMs: number;
  /** Style, layout and paint at the end of the frame. */
  readonly renderMs: number;
  readonly scripts: readonly string[];
}

test("search work never blocks the main thread for over 50 ms, with a 4× slower CPU", async ({
  page,
}) => {
  await throttle(page, 4);
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  // Long Animation Frames (Chrome 123+) split each slow frame into script time (attributed to
  // its source) and rendering time. A plain long-task count cannot tell the search engines'
  // work from ordinary style/layout/paint of the results page, which any design would pay.
  await page.evaluate(() => {
    type Loaf = PerformanceEntry & {
      renderStart: number;
      scripts: {
        duration: number;
        forcedStyleAndLayoutDuration: number;
        invoker: string;
        sourceFunctionName: string;
        sourceURL: string;
      }[];
    };
    const w = window as unknown as { __frames: SlowFrame[] };
    w.__frames = [];
    new PerformanceObserver((list) => {
      for (const e of list.getEntries() as Loaf[]) {
        const scriptMs = e.scripts.reduce((n, x) => n + x.duration, 0);
        const end = e.startTime + e.duration;
        w.__frames.push({
          duration: e.duration,
          scriptMs,
          forcedLayoutMs: e.scripts.reduce((n, x) => n + x.forcedStyleAndLayoutDuration, 0),
          renderMs: e.renderStart > 0 ? end - e.renderStart : 0,
          scripts: e.scripts
            .filter((x) => x.duration >= 5)
            .map(
              (x) =>
                `${x.invoker} ${x.sourceFunctionName || ""}@${x.sourceURL.split("/").pop() ?? ""} ${x.duration.toFixed(0)} ms`,
            ),
        });
      }
    }).observe({ type: "long-animation-frame", buffered: false });
  });
  // Searches from the results page's own box: no reload, so the observer keeps running.
  for (const q of QUERIES.slice(0, 3)) await timedSearch(page, q);
  const frames = await page.evaluate(
    () => (window as unknown as { __frames?: SlowFrame[] }).__frames ?? [],
  );
  for (const f of frames) {
    console.log(
      `frame ${f.duration.toFixed(0)} ms: script ${f.scriptMs.toFixed(0)} ms (forced layout ${f.forcedLayoutMs.toFixed(0)} ms), render ${f.renderMs.toFixed(0)} ms${f.scripts.length > 0 ? ` (${f.scripts.join("; ")})` : ""}`,
    );
  }
  const maxScript = Math.max(0, ...frames.map((f) => f.scriptMs));
  const maxRender = Math.max(0, ...frames.map((f) => f.renderMs));
  test
    .info()
    .annotations.push(
      { type: "max_script_ms", description: maxScript.toFixed(0) },
      { type: "max_render_ms", description: maxRender.toFixed(0) },
    );
  console.log(
    `max script per frame ${maxScript.toFixed(0)} ms; max render per frame ${maxRender.toFixed(0)} ms`,
  );
  expect(maxScript).toBeLessThanOrEqual(50);
});
