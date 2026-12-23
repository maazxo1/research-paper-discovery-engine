import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

/**
 * Runs alone, after the functional projects (playwright.config.ts): parallel workers sharing
 * one local wrangler dev would measure contention, not the page.
 */
const fixture = (): { paper42: { key: string; title: string } } =>
  JSON.parse(readFileSync(join(import.meta.dirname, ".fixture-expect.json"), "utf8"));

test("paper page p95 time-to-title ≤ 800 ms (warm cache)", async ({ page }) => {
  const { paper42 } = fixture();
  await page.goto(`/p/${paper42.key}`);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(paper42.title);
  const times: number[] = [];
  for (let i = 0; i < 20; i++) {
    const t0 = Date.now();
    await page.goto(`/p/${paper42.key}`);
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(paper42.title);
    times.push(Date.now() - t0);
  }
  times.sort((a, b) => a - b);
  const p95 = times[Math.ceil(0.95 * times.length) - 1] ?? Number.POSITIVE_INFINITY;
  test.info().annotations.push({ type: "p95_ms", description: String(p95) });
  expect(p95).toBeLessThanOrEqual(800);
});

test("citation map layout never blocks the main thread for over 50 ms, with a 4× slower CPU", async ({
  page,
}) => {
  const { paper42 } = fixture();
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Emulation.setCPUThrottlingRate", { rate: 4 });
  await page.goto(`/p/${paper42.key}`);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(paper42.title);
  await page.evaluate(() => {
    type Loaf = PerformanceEntry & { scripts: { duration: number }[] };
    const w = window as unknown as { __script: number[] };
    w.__script = [];
    new PerformanceObserver((list) => {
      for (const e of list.getEntries() as Loaf[]) {
        w.__script.push(e.scripts.reduce((n, x) => n + x.duration, 0));
      }
    }).observe({ type: "long-animation-frame", buffered: false });
  });
  // Client-side navigation keeps the observer: the map's chunk, data and layout all count.
  await page.getByRole("link", { name: /Citation map/ }).click();
  await expect(page.getByRole("img", { name: /Citation map/ })).toHaveAttribute(
    "data-nodes",
    /^[1-9]\d*$/,
  );
  await page.waitForTimeout(500);
  const script = await page.evaluate(() => (window as unknown as { __script: number[] }).__script);
  const max = Math.max(0, ...script);
  test.info().annotations.push({ type: "max_script_ms", description: max.toFixed(0) });
  console.log(`citation map: ${script.length} long frames, max script ${max.toFixed(0)} ms`);
  expect(max).toBeLessThanOrEqual(50);
});
