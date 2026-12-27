/**
 * The pipeline's evaluation reimplements the blend (`eval/rerank.py`). This fixture ties the
 * two together: it is generated here from `blendOrder` and replayed by
 * pipeline/tests/test_rerank.py. Regenerate with `UPDATE_FIXTURES=1 pnpm test`.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { blendOrder } from "@rpde/ranking";
import { expect, it } from "vitest";

const PATH = fileURLToPath(
  new URL("../../../pipeline/tests/fixtures/blend-parity.json", import.meta.url),
);

/** Small deterministic generator (mulberry32). */
function rng(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

function cases() {
  const r = rng(7);
  const round = (x: number) => Number(x.toPrecision(6));
  const out = [];
  for (let c = 0; c < 24; c++) {
    const n = 2 + Math.floor(r() * 19);
    const ltr = Array.from({ length: n }, () => round(r() * 6 - 3)).sort((a, b) => b - a);
    const ce = Array.from({ length: n }, () => round(r() ** 4));
    const alpha = c % 11 === 0 ? 0 : (c % 11) / 10;
    out.push({ ce, ltr, alpha, order: blendOrder(ce, ltr, alpha).order });
  }
  // A flat list carries no signal; all-equal blends keep the input order.
  for (const [ce, ltr] of [
    [
      [0.5, 0.5, 0.5],
      [3, 2, 1],
    ],
    [
      [0.1, 0.9, 0.5],
      [1, 1, 1],
    ],
  ] as const) {
    out.push({ ce: [...ce], ltr: [...ltr], alpha: 0.5, order: blendOrder(ce, ltr, 0.5).order });
  }
  return `${JSON.stringify({ cases: out }, null, 1)}\n`;
}

it("the blend fixture replayed by the pipeline is current", () => {
  if (process.env.UPDATE_FIXTURES === "1") writeFileSync(PATH, cases());
  expect(readFileSync(PATH, "utf8").replaceAll("\r\n", "\n")).toBe(cases());
});
