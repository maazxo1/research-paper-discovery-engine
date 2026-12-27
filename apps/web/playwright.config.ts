import { defineConfig, devices } from "@playwright/test";

/**
 * End-to-end tests against `wrangler dev`: the real Worker and assets server, serving the
 * built SPA plus the 600-paper fixture index (e2e/global-setup.ts prepares the site).
 * `--local` keeps Workers AI out, so the tests need no Cloudflare login and use no allowance.
 * `pnpm --filter @rpde/web e2e` builds the app first; the server command prepares the site.
 */
const PORT = 8799;
/** Must match e2e/status.spec.ts. */
const STATUS_TOKEN = "e2e-status-token-0123456789abcdef";

export default defineConfig({
  testDir: "e2e",
  fullyParallel: true,
  // One local Worker serves every test; more browsers at once only starve it as it starts.
  workers: 3,
  // Full-page pictures, for the author to look at, are only taken outside CI: a slow runner
  // needs over 30 s for one.
  reporter: [["list"]],
  use: { baseURL: `http://localhost:${PORT}`, trace: "retain-on-failure" },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"] }, testIgnore: /(perf|live)\.spec/ },
    { name: "mobile", use: { ...devices["Pixel 7"] }, testIgnore: /(perf|live)\.spec/ },
    {
      name: "perf",
      use: { ...devices["Desktop Chrome"] },
      testMatch: /perf\.spec/,
      dependencies: ["desktop", "mobile"],
    },
  ],
  webServer: {
    command: `npx tsx ../web/e2e/prepare-site.ts && npx wrangler d1 migrations apply rpde-db --local && npx wrangler dev --assets ../web/e2e/.site --port ${PORT} --ip 127.0.0.1 --local --var ADMIN_TOKEN:${STATUS_TOKEN}`,
    cwd: "../worker",
    url: `http://localhost:${PORT}/v1/health`,
    reuseExistingServer: false,
    timeout: 120_000,
  },
});
