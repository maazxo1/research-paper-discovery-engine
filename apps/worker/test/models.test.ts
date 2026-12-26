import { env } from "cloudflare:workers";
import { afterEach, describe, expect, it, vi } from "vitest";
import { isRetired, logModelFailure, MODELS } from "../src/ai/models.js";
import { clearEmbedMemory, workersAiEmbedder } from "../src/embed.js";

const RETIRED = new Error("5028: @cf/x was deprecated on 2026-11-20. Please use another model.");
const ctx = { waitUntil: () => {} };

afterEach(() => vi.restoreAllMocks());

describe("a retired model", () => {
  it("is told apart from a passing failure", () => {
    expect(isRetired(RETIRED)).toBe(true);
    expect(isRetired(new Error("3040: capacity temporarily exceeded"))).toBe(false);
    expect(isRetired(new Error("request 150280 failed"))).toBe(false);
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    logModelFailure(MODELS.rerank, RETIRED, "req-1");
    logModelFailure(MODELS.rerank, new Error("timeout"));
    expect(JSON.parse(error.mock.calls[0]?.[0] as string)).toMatchObject({
      msg: "model retired",
      model: MODELS.rerank,
      request_id: "req-1",
    });
    expect(JSON.parse(warn.mock.calls[0]?.[0] as string).msg).toBe("model call failed");
  });

  it("leaves the search without a query vector, not without an answer", async () => {
    clearEmbedMemory();
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const broken = {
      ...env,
      AI: {
        run: async () => {
          throw RETIRED;
        },
      },
    } as unknown as Env;
    const r = await workersAiEmbedder(broken).embed("a query nobody asked before", ctx);
    expect(r).toEqual({ ok: false, reason: "error" });
    expect(error).toHaveBeenCalledOnce();
  });
});
