import { env } from "cloudflare:test";
import { expect, it, vi } from "vitest";
import { app } from "../src/index.js";
import { getIndex } from "../src/index-state.js";
import { WARM_UP_ROUNDS, warmUp } from "../src/search/warm-up.js";

it("the start-up searches run the real rank route to the end, without I/O or random values", async () => {
  const { handle, hot } = await getIndex(env);
  await Promise.all([hot.loadFeatures(), hot.loadModel()]);
  // Global scope forbids these. In production a failed warm-up is only logged, so a change
  // that starts to need one, or makes a search fail, has to show here.
  // (It also forbids real responses, which only a packed build can show: see smoke.ts.)
  const real = globalThis.Response;
  const random = vi.spyOn(crypto, "getRandomValues");
  const uuid = vi.spyOn(crypto, "randomUUID");
  const timer = vi.spyOn(globalThis, "setTimeout");
  const warned = vi.spyOn(console, "warn");
  try {
    const answered = await warmUp({
      fetch: app.fetch,
      indexVersion: handle.v,
      nDocs: handle.manifest.corpus.n_docs,
    });
    expect(answered).toBe(WARM_UP_ROUNDS);
    expect(globalThis.Response).toBe(real);
    for (const spy of [random, uuid, timer, warned]) expect(spy).not.toHaveBeenCalled();
  } finally {
    vi.restoreAllMocks();
  }
});
