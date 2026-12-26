import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { cloudflareTest, readD1Migrations } from "@cloudflare/vitest-plugin";
import { defineConfig } from "vitest/config";

const require = createRequire(import.meta.url);
const SITE = resolve(import.meta.dirname, "test/.fixture-site");
const EXPECT = resolve(import.meta.dirname, "test/.fixture-expect.json");

export default defineConfig(async () => {
  execFileSync(
    process.execPath,
    [require.resolve("tsx/cli"), "test/build-fixture-index.ts", SITE, EXPECT],
    {
      stdio: "inherit",
    },
  );
  const migrations = await readD1Migrations("./migrations");
  return {
    plugins: [
      cloudflareTest({
        wrangler: { configPath: "./wrangler.jsonc" },
        // Workers AI is always remote; tests inject a fake embedder and never call it.
        remoteBindings: false,
        miniflare: {
          bindings: {
            TEST_MIGRATIONS: migrations,
            // Signs rerank tokens in tests (production: `wrangler secret put RERANK_KEY`).
            RERANK_KEY: "test-rerank-key",
            DELTA_SEARCH_ENABLED: "1",
            TEST_FIXTURE: JSON.parse(readFileSync(EXPECT, "utf8")),
          },
          // The real assets server, pointed at the fixture index instead of ./public.
          assets: { directory: SITE, binding: "ASSETS" },
        },
      }),
    ],
    test: { setupFiles: ["./test/apply-migrations.ts"] },
  };
});
