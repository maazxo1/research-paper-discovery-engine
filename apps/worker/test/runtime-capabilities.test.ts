import { describe, expect, it } from "vitest";

// Phase-1 step 1.0: runtime features the index readers rely on (docs/04 §5, ADR-021).
describe("workerd runtime capabilities", () => {
  it("DecompressionStream supports deflate-raw", async () => {
    // "hello hello hello" compressed with zlib.deflateRawSync (Node), as the builder will write it.
    const compressed = Uint8Array.from([203, 72, 205, 201, 201, 87, 200, 64, 144, 0]);
    const stream = new Blob([compressed])
      .stream()
      .pipeThrough(new DecompressionStream("deflate-raw"));
    const text = await new Response(stream).text();
    expect(text).toBe("hello hello hello");
  });
});
