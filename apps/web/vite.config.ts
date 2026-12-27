import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";
import { securityHeaders } from "./scripts/security-headers.js";

/**
 * The SPA builds into the Worker's static assets (apps/worker/public), next to the index
 * in public/idx, so `emptyOutDir` must stay off: scripts/clean-public.mjs removes only the
 * previous app build. In dev, index files and the API come from `wrangler dev` (:8787).
 */
export default defineConfig({
  plugins: [react(), tailwindcss(), securityHeaders()],
  // Unit/component tests only; e2e/ is Playwright (pnpm --filter @rpde/web e2e).
  test: { include: ["test/**/*.test.{ts,tsx}"] },
  build: {
    outDir: "../worker/public",
    emptyOutDir: false,
    assetsDir: "app",
    target: "es2023",
  },
  server: {
    proxy: {
      "/idx": "http://localhost:8787",
      "/v1": "http://localhost:8787",
    },
  },
});
