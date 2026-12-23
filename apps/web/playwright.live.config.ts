import { defineConfig, devices } from "@playwright/test";

/**
 * Speed checks against the deployed site (ADR-031 gate): real CDN, real Worker, simulated
 * networks. Run after a deploy:
 *   LIVE_BASE_URL=https://rpde.<account>.workers.dev pnpm --filter @rpde/web exec \
 *     playwright test -c playwright.live.config.ts
 * Each search embeds one query on Workers AI (~0.03–0.05 neurons).
 */
export default defineConfig({
  testDir: "e2e",
  testMatch: /live\.spec/,
  workers: 1,
  reporter: [["list"]],
  timeout: 120_000,
  use: {
    ...devices["Desktop Chrome"],
    baseURL: process.env.LIVE_BASE_URL ?? "https://rpde.maazmalikmm7.workers.dev",
    // No tracing: its DOM snapshots run on the page's main thread during every action and
    // would be measured as the app's own long tasks.
    trace: "off",
  },
});
