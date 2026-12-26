import { defineConfig } from "vitest/config";

// These tests build whole indexes, which can pass the default 5 s on a busy machine. Same limit as CI.
export default defineConfig({ test: { testTimeout: 60_000 } });
