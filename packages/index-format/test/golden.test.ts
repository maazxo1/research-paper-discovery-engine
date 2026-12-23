import { describe, expect, it } from "vitest";
import { sampleFiles } from "./samples.js";

/**
 * Golden binaries: the exact bytes of one small file per kind, as a hex dump. Any change to
 * an encoder shows up here as a reviewable diff. Once an index is deployed, a deliberate format
 * change must also bump FORMAT_VERSION (and keep readers able to read N−1, doc 04 §3.1).
 */
function hexdump(b: Uint8Array): string {
  const lines: string[] = [];
  for (let i = 0; i < b.length; i += 32) {
    lines.push(
      `${i.toString(16).padStart(6, "0")}  ${[...b.subarray(i, i + 32)].map((x) => x.toString(16).padStart(2, "0")).join(" ")}`,
    );
  }
  return lines.join("\n");
}

describe("golden binaries", () => {
  it("encoders produce exactly the recorded bytes", async () => {
    const files = sampleFiles();
    const dump = Object.entries(files)
      .map(([name, bytes]) => `== ${name} (${bytes.length} bytes)\n${hexdump(bytes)}`)
      .join("\n\n");
    await expect(`${dump}\n`).toMatchFileSnapshot("./__snapshots__/golden-v2.hex");
  });

  it("encoders are deterministic", () => {
    const a = sampleFiles();
    const b = sampleFiles();
    for (const k of Object.keys(a)) expect(b[k]).toEqual(a[k]);
  });
});
