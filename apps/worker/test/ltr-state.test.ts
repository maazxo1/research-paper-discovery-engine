import type { LtrModel } from "@rpde/index-format";
import { describe, expect, it } from "vitest";
import { ltrState } from "../src/search/shape.js";

const model = {} as LtrModel;
const same = () => true;

describe("ltrState (ADR-034)", () => {
  it("is off without a declared model: the fused order is configured, not degraded", () => {
    expect(ltrState(true, false, null, true, same)).toBe("off");
  });
  it("is off when the request does not want it", () => {
    expect(ltrState(false, true, model, true, same)).toBe("off");
  });
  it("is ready with a declared, loaded, matching model and engine signals", () => {
    expect(ltrState(true, true, model, true, same)).toBe("ready");
  });
  it("is degraded when a declared model cannot be used", () => {
    expect(ltrState(true, true, null, true, same)).toBe("degraded");
    expect(ltrState(true, true, model, false, same)).toBe("degraded");
    expect(ltrState(true, true, model, true, () => false)).toBe("degraded");
  });
});
