import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { inlineScriptHashes, PLACEHOLDER } from "../scripts/security-headers.js";

const web = join(import.meta.dirname, "..");

describe("content security policy", () => {
  it("hashes inline scripts only, as the browser reads them", () => {
    // The example of the CSP specification.
    const alert = "'sha256-qznLcsROx4GACP2dm0UCKCzCG+HiZ1guq6ZZDob/Tng='";
    expect(inlineScriptHashes("<script>alert('Hello, world.');</script>")).toEqual([alert]);
    expect(inlineScriptHashes('<script type="module" src="/a.js"></script>')).toEqual([]);
    expect(inlineScriptHashes("<script>\r\na\r\n</script>")).toEqual(
      inlineScriptHashes("<script>\na\n</script>"),
    );
  });

  it("allows index.html's scripts by hash and nothing inline otherwise", () => {
    expect(inlineScriptHashes(readFileSync(join(web, "index.html"), "utf8"))).toHaveLength(1);
    const headers = readFileSync(join(web, "public/_headers"), "utf8");
    expect(headers).toContain(`script-src 'self' ${PLACEHOLDER};`);
    expect(headers).not.toContain("unsafe-");
  });
});
