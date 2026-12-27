import type { PaperReader } from "@rpde/index-access";
import type { DocRecord } from "@rpde/index-format";
import { describe, expect, it, vi } from "vitest";
import { toBibtex, toRis } from "../src/lib/library/export.js";
import {
  addCollection,
  applyChange,
  type Change,
  type Collection,
  collectionsByName,
  completeInfo,
  EMPTY,
  isSaved,
  type Library,
  MARKER_MS,
  MAX_PAPERS,
  type PaperInfo,
  removeCollection,
  removePaper,
  renameCollection,
  restorePaper,
  type SavedPaper,
  savedPapers,
  savePaper,
  setInCollection,
  setNote,
} from "../src/lib/library/library.js";
import { type LibraryBackend, LibraryStore } from "../src/lib/library/store.js";
import { balance, combineSimilar, suggestPapers } from "../src/lib/library/suggest.js";

const info = (title: string, over: Partial<PaperInfo> = {}): PaperInfo => ({
  title,
  authors: ["Ada Lovelace"],
  nAuthors: 1,
  venue: "",
  year: 2020,
  openAccess: false,
  retracted: false,
  ids: null,
  ...over,
});
/** Runs steps on a library, one time unit apart. */
const run = (...steps: ((l: Library, now: number) => Change)[]): Library =>
  steps.reduce((l, f, i) => applyChange(l, f(l, 100 + i)), EMPTY);
const save = (key: string) => (l: Library, now: number) => savePaper(l, key, info(key), now);

describe("the library", () => {
  it("saves once, newest first, and keeps the note when saved again", () => {
    const l = run(save("a"), save("b"), (x, t) => setNote(x, "a", " why ", t), save("a"));
    expect(savedPapers(l).map((p) => p.key)).toEqual(["b", "a"]);
    expect(l.papers.get("a")?.note).toBe("why");
  });

  it("leaves a marker without content when a paper is removed, and undoes it", () => {
    const l = run(save("a"), (x, t) => setNote(x, "a", "mine", t));
    const was = l.papers.get("a") as SavedPaper;
    const gone = applyChange(l, removePaper(l, "a", 200));
    expect(isSaved(gone, "a")).toBe(false);
    expect(JSON.stringify(gone.papers.get("a"))).not.toMatch(/mine|Lovelace/);
    const back = applyChange(gone, restorePaper(gone, was, 201));
    expect(back.papers.get("a")).toEqual({ ...was, updatedAt: 201 });
  });

  it("orders changes even when the clock goes backwards", () => {
    const l = run(save("a"));
    const gone = applyChange(l, removePaper(l, "a", 5));
    expect(gone.papers.get("a")?.updatedAt).toBeGreaterThan(l.papers.get("a")?.updatedAt ?? 0);
  });

  it("refuses more than the limit", () => {
    const papers = Array.from({ length: MAX_PAPERS }, (_, i) => ({
      ...(run(save("x")).papers.get("x") as SavedPaper),
      key: `k${i}`,
    }));
    const full = applyChange(EMPTY, { papers });
    expect(() => savePaper(full, "new", info("new"), 1)).toThrow(/full/);
    expect(savePaper(full, "k1", info("k1"), 1)).toEqual({});
  });

  it("manages collections: names are unique, removing one keeps its papers", () => {
    const l = run(
      save("a"),
      (x, t) => addCollection(x, "1", " Graph   nets ", t),
      (x, t) => setInCollection(x, "a", "1", true, t),
    );
    expect(collectionsByName(l).map((c) => c.name)).toEqual(["Graph nets"]);
    expect(savedPapers(l, "1")).toHaveLength(1);
    expect(() => addCollection(l, "2", "graph nets", 1)).toThrow(/already/);
    expect(() => addCollection(l, "2", "  ", 1)).toThrow(/name/);
    expect(renameCollection(l, "1", "GRAPH NETS", 9).collections?.[0]?.name).toBe("GRAPH NETS");
    expect(setInCollection(l, "a", "missing", true, 9)).toEqual({});
    const less = applyChange(l, removeCollection(l, "1", 300));
    expect(collectionsByName(less)).toEqual([]);
    expect(less.papers.get("a")).toMatchObject({ collections: [], deletedAt: null });
  });

  it("fills in what an export needs, once", () => {
    const l = run(save("a"));
    const rec = {
      authors: [{ name: "Ada Lovelace" }, { name: "Alan Turing" }],
      nAuthors: 2,
      venueName: "Mind",
      doi: "10.1/x",
      arxivId: "",
      pubDate: "",
    } as unknown as DocRecord;
    const full = applyChange(l, completeInfo(l, "a", rec, 200));
    expect(full.papers.get("a")?.info).toMatchObject({
      authors: ["Ada Lovelace", "Alan Turing"],
      venue: "Mind",
      ids: { doi: "10.1/x", arxiv: null, pubDate: null },
    });
    expect(completeInfo(full, "a", rec, 201)).toEqual({});
  });
});

const paper = (key: string, i: PaperInfo, note = ""): SavedPaper => ({
  key,
  info: i,
  note,
  collections: [],
  savedAt: 1,
  updatedAt: 1,
  deletedAt: null,
});

describe("export", () => {
  const conf = paper(
    "doi:10.1/a_b",
    info("Attention & {all}: 100% of $it_", {
      authors: ["Ashish Vaswani", "Research and Development, Inc."],
      nAuthors: 12,
      venue: "Proceedings of X",
      ids: { doi: "10.1/a_b", arxiv: null, pubDate: "2017-06-12" },
    }),
    "read\nthis",
  );
  const pre = paper(
    "arxiv:1706.03762",
    info("The Attention", {
      authors: ["Ashish Vaswani"],
      year: 2020,
      ids: { doi: null, arxiv: "1706.03762", pubDate: null },
    }),
  );

  it("writes BibTeX with escaped text, whole names and distinct keys", () => {
    const bib = toBibtex([conf, pre, pre]);
    expect(bib).toContain("@inproceedings{vaswani2020attention,");
    expect(bib).toContain("title = {{Attention \\& \\{all\\}: 100\\% of \\$it\\_}}");
    expect(bib).toContain(
      "author = {Ashish Vaswani and {Research and Development, Inc.} and others}",
    );
    expect(bib).toContain("booktitle = {Proceedings of X}");
    expect(bib).toContain("doi = {10.1/a_b}");
    expect(bib).toContain("@misc{vaswani2020attentiona,");
    expect(bib).toContain("@misc{vaswani2020attentionb,");
    expect(bib).toContain("eprint = {1706.03762}");
    expect(bib).toContain("url = {https://arxiv.org/abs/1706.03762}");
  });

  it("keeps every entry's braces balanced, whatever the title", () => {
    for (const t of ["}", "{{", "\\", "a}b{c", "日本語 title", ""]) {
      const bib = toBibtex([paper("oa:W1", info(t))]).replace(/\\[{}]/g, "");
      expect(bib.split("{").length, t).toBe(bib.split("}").length);
    }
  });

  it("writes RIS", () => {
    const ris = toRis([conf]);
    expect(ris.startsWith("TY  - CONF\r\nTI  - Attention & {all}")).toBe(true);
    expect(ris).toContain("AU  - Vaswani, Ashish\r\n");
    expect(ris).toContain("DA  - 2017/06/12\r\n");
    expect(ris).toContain("N1  - read this\r\n");
    expect(ris.endsWith("ER  - \r\n")).toBe(true);
  });
});

describe("suggestions", () => {
  it("adds up the lists and leaves the saved papers out", () => {
    const got = combineSimilar([
      {
        key: "a",
        doc: 1,
        similar: [
          { doc: 2, score: 200 },
          { doc: 7, score: 90 },
          { doc: 8, score: 150 },
        ],
      },
      { key: "b", doc: 2, similar: [{ doc: 7, score: 100 }] },
    ]);
    expect(got).toEqual([
      { doc: 7, score: 190, because: ["b", "a"] },
      { doc: 8, score: 150, because: ["a"] },
    ]);
  });

  it("gives every saved paper a share of the list", () => {
    const from = (key: string, doc: number, score: number) => ({ doc, score, because: [key] });
    const strong = Array.from({ length: 10 }, (_, i) => from("a", i, 250 - i));
    const weak = [from("b", 20, 120), from("b", 21, 110)];
    const got = balance([...strong, ...weak], 8);
    expect(got[0]?.doc).toBe(0);
    expect(got.filter((c) => c.because[0] === "b").length).toBeGreaterThan(0);
    expect(balance(strong, 3).map((c) => c.doc)).toEqual([0, 1, 2]);
    expect(balance([...strong, ...weak], 99)).toHaveLength(12);
  });

  const card = (key: string, flags = 0) => ({ key, title: key, authors: [], nAuthors: 0, flags });
  const reader = (lists: Record<string, number[] | Error>) =>
    ({
      similarTo: async (k: string) => {
        const l = lists[k];
        if (l instanceof Error) throw l;
        return l === undefined
          ? null
          : { doc: 1000, similar: l.map((doc, i) => ({ doc, score: 200 - i, components: 0 })) };
      },
      cardsOf: async (docs: readonly number[]) => ({
        cards: new Map(docs.map((d) => [d, card(`k${d}`, d === 3 ? 2 : 0)])),
        partial: false,
      }),
    }) as unknown as Pick<PaperReader, "similarTo" | "cardsOf">;

  it("reads on when the best ones are saved already, and skips retracted papers", async () => {
    const docs = Array.from({ length: 40 }, (_, i) => i);
    const saved = ["seed", ...docs.slice(4, 20).map((d) => `k${d}`)];
    const got = await suggestPapers(reader({ seed: docs }), saved);
    expect(got.map((s) => s.paper.key).slice(0, 5)).toEqual(["k0", "k1", "k2", "k20", "k21"]);
    expect(got).toHaveLength(12);
  });

  it("works with part of the lists, and fails when none could be read", async () => {
    const some = await suggestPapers(reader({ a: [5], b: new Error("offline") }), ["a", "b"]);
    expect(some.map((s) => s.paper.key)).toEqual(["k5"]);
    await expect(suggestPapers(reader({ b: new Error("offline") }), ["b"])).rejects.toThrow();
    expect(await suggestPapers(reader({}), ["gone"])).toEqual([]);
  });
});

describe("the store", () => {
  const memory = (seed: { papers?: SavedPaper[]; collections?: Collection[] } = {}) => {
    const papers = new Map((seed.papers ?? []).map((p) => [p.key, p]));
    const backend: LibraryBackend = {
      read: async () => ({ papers: [...papers.values()], collections: seed.collections ?? [] }),
      write: async (c) => {
        for (const p of c.papers ?? []) papers.set(p.key, p);
      },
      forget: async (keys) => {
        for (const k of keys) papers.delete(k);
      },
    };
    return { backend, papers };
  };

  it("loads before it changes anything, writes, and tells other tabs", async () => {
    const { backend, papers } = memory({ papers: [paper("old", info("old"))] });
    const send = vi.fn();
    const store = new LibraryStore(backend, { send, onMessage() {} }, () => 500);
    await store.update(save("new"));
    expect([...papers.keys()]).toEqual(["old", "new"]);
    expect(savedPapers(store.getSnapshot().library)).toHaveLength(2);
    expect(send).toHaveBeenCalledTimes(1);
    await store.update(save("new"));
    expect(send).toHaveBeenCalledTimes(1);
  });

  it("shows what another tab wrote", async () => {
    const { backend, papers } = memory();
    let heard = () => {};
    const store = new LibraryStore(backend, { send() {}, onMessage: (f) => (heard = f) });
    await store.load();
    papers.set("x", paper("x", info("x")));
    heard();
    await vi.waitFor(() => expect(isSaved(store.getSnapshot().library, "x")).toBe(true));
  });

  it("works without storage, and says so", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const no = () => Promise.reject(new Error("blocked"));
    const store = new LibraryStore({ read: no, write: no, forget: no });
    await store.update(save("a"));
    expect(store.getSnapshot()).toMatchObject({ ready: true, persistent: false });
    expect(isSaved(store.getSnapshot().library, "a")).toBe(true);
    vi.restoreAllMocks();
  });

  it("forgets old markers", async () => {
    const marker = { ...paper("m", info("")), deletedAt: 1 };
    const { backend, papers } = memory({ papers: [marker, paper("p", info("p"))] });
    await new LibraryStore(backend, null, () => MARKER_MS + 2).load();
    expect([...papers.keys()]).toEqual(["p"]);
  });
});
