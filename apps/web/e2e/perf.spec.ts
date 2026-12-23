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
