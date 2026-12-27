/**
 * Completes the Content-Security-Policy in the built `_headers` (ADR-045). index.html holds one
 * small inline script; the policy allows it by its SHA-256, computed from the built page so the
 * two cannot drift apart.
 */
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Plugin } from "vite";

export const PLACEHOLDER = "{{inline-script-hashes}}";

/** CSP sources for every inline script of a page, over the text as the browser parses it. */
export function inlineScriptHashes(html: string): string[] {
  // HTML parsing turns CRLF into LF before the browser hashes the script.
  const page = html.replace(/\r\n?/g, "\n");
  return [...page.matchAll(/<script(?![^>]*\ssrc=)[^>]*>([\s\S]*?)<\/script>/g)].map(
    (m) =>
      `'sha256-${createHash("sha256")
        .update(m[1] as string)
        .digest("base64")}'`,
  );
}

export function securityHeaders(): Plugin {
  let outDir = "";
  return {
    name: "rpde-security-headers",
    apply: "build",
    configResolved(config) {
      outDir = join(config.root, config.build.outDir);
    },
    closeBundle() {
      const file = join(outDir, "_headers");
      const headers = readFileSync(file, "utf8");
      if (!headers.includes(PLACEHOLDER)) throw new Error(`_headers: no ${PLACEHOLDER}`);
      const hashes = inlineScriptHashes(readFileSync(join(outDir, "index.html"), "utf8"));
      writeFileSync(file, headers.replace(PLACEHOLDER, hashes.join(" ")));
    },
  };
}
