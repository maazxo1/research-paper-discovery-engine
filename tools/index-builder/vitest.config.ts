import { defineConfig } from "vitest/config";

// These tests build whole indexes. They take 1 to 3 s on a developer PC and about 10 s on
// GitHub's shared runners, over the 5 s default.
export default defineConfig({ test: { testTimeout: 60_000 } });
