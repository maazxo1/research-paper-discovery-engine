import { describe, expect, it } from "vitest";
import { displayOrder } from "../src/lib/display-order.js";
import type { Hit } from "../src/lib/search-query.js";

const hit = (doc: number, title: string | null): Hit => ({
  doc,
  rank: doc,
  isNew: false,
  key: `W${doc}`,
  url: null,
  loading: title === null,
  snippet: "",
  paper:
    title === null
      ? null
      : {
          title,
          authors: [],
          nAuthors: 0,
          venue: "",
          year: 2020,
          cites: 0,
          openAccess: false,
          retracted: false,
          preprint: false,
        },
});
const q = "Deep residual learning";
const hits = [hit(1, `${q}: a survey`), hit(2, "Deep Residual Learning."), hit(3, "Other")];
const docs = (h: readonly Hit[]) => h.map((x) => x.doc);

describe("displayOrder", () => {
  it("shows the exact title first, with ranks renumbered", () => {
    const out = displayOrder(hits, null, { q });
    expect(docs(out)).toEqual([2, 1, 3]);
    expect(out.map((h) => h.rank)).toEqual([1, 2, 3]);
  });

  it("keeps it first after the cross-encoder reorders the page", () => {
    expect(docs(displayOrder(hits, { order: [3, 1, 2] }, { q }))).toEqual([2, 3, 1]);
  });

  it("leaves out papers that show an excluded phrase, after the cross-encoder had them all", () => {
    const marked = hits.map((h) => (h.doc === 1 ? { ...h, excluded: true } : h));
    const out = displayOrder(marked, { order: [3, 1, 2] }, { q: "learning" });
    expect(docs(out)).toEqual([3, 2]);
    expect(out.map((h) => h.rank)).toEqual([1, 2]);
    expect(docs(displayOrder(marked, null, { q: "learning", page: 2 }))).toEqual([2, 3]);
  });

  it("leaves other sort orders, later pages and rows still loading alone", () => {
    expect(displayOrder(hits, null, { q, sort: "recent" })).toBe(hits);
    expect(displayOrder(hits, null, { q, page: 2 })).toBe(hits);
    const loading = [hit(1, "x"), hit(2, null)];
    expect(displayOrder(loading, null, { q })).toBe(loading);
  });
});
