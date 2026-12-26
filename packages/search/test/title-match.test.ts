import { describe, expect, it } from "vitest";
import { promoteExactTitle, titleKey } from "../src/title-match.js";

const rows = [
  "Deep Residual Learning for Image Recognition: A Survey",
  "Wide Residual Networks",
  "Deep Residual Learning for Image Recognition",
];
const id = (s: string): string => s;

describe("promoteExactTitle", () => {
  it("moves the exact title ahead of a longer one and keeps the rest in order", () => {
    expect(promoteExactTitle("deep residual learning for image recognition", rows, id)).toEqual([
      rows[2],
      rows[0],
      rows[1],
    ]);
  });

  it("ignores case, punctuation, accents and spacing", () => {
    expect(titleKey("  BERT: Pre-training of “Deep”  Résumés. ")).toBe(
      "bert pre training of deep resumes",
    );
    expect(promoteExactTitle('"Wide  residual-networks!"', rows, id)[0]).toBe(rows[1]);
  });

  it("keeps the order of several papers with the same title", () => {
    const same = [{ t: "x" }, { t: "A b c", n: 1 }, { t: "a B c.", n: 2 }];
    expect(promoteExactTitle("a b c", same, (r) => r.t)).toEqual([same[1], same[2], same[0]]);
  });

  it("returns the same array when nothing moves", () => {
    expect(promoteExactTitle("residual learning for images", rows, id)).toBe(rows);
    expect(promoteExactTitle(rows[0] as string, rows, id)).toBe(rows);
    // Too short to be a title search; rows still loading have no title.
    const short = ["x", "Attention"];
    expect(promoteExactTitle("attention", short, id)).toBe(short);
    expect(promoteExactTitle("a b c", rows, () => null)).toBe(rows);
    expect(promoteExactTitle("", ["", "x"], id)[0]).toBe("");
  });
});
