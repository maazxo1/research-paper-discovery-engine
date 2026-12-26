import { expect, it } from "vitest";
import { parseRankBody, signalsOf } from "../src/search/rank-route.js";
import { warmUp } from "../src/search/warm-up.js";

it("the start-up warm-up runs the real ranking path to the end", () => {
  // 8 rounds of a full pool: a change that makes a round fail or skip shows here, because in
  // production a failed warm-up is only logged.
  expect(warmUp({ parse: parseRankBody, signalsOf })).toBe(8 * 200);
});
