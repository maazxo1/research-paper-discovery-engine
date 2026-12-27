// @vitest-environment jsdom
import { memorySource } from "@rpde/index-access";
import { buildIndex } from "@rpde/index-builder";
import { fixtureCorpus } from "@rpde/index-builder/fixture";
import { paperKey, paths } from "@rpde/index-format";
import { analyzeQuery } from "@rpde/tokenizer";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createMemoryHistory, RouterProvider } from "@tanstack/react-router";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { citationFraction, formatCount } from "../src/components/CitationRule.js";
import { IndexClientContext, SearchApiContext } from "../src/context.js";
import { highlight } from "../src/lib/highlight.js";
import { createIndexClient } from "../src/lib/index-client.js";
import {
  degradedNotes,
  httpSearchApi,
  type SearchApi,
  SearchError,
  type SearchResponse,
  toApiQuery,
  validateSearchState,
} from "../src/lib/search-api.js";
import { runSearch } from "../src/lib/search-query.js";
import { makeRouter } from "../src/router.js";
import { toPaperKey } from "../src/routes/Home.js";

const corpus = fixtureCorpus();
const built = buildIndex(corpus, {
  indexVersion: 1,
  builtAt: "2026-12-23T00:00:00Z",
  gitSha: "test",
  snapshot: "fixture",
  skipAnnGate: true,
});
const files = [
  ...built.files,
  { path: paths.manifest, bytes: new TextEncoder().encode(JSON.stringify(built.manifest)) },
];

const indexClient = createIndexClient(memorySource(files));

/** Never answers: for pages that must not search. */
const noSearch: SearchApi = () => Promise.reject(new Error("unexpected search"));

function renderAt(url: string, api: SearchApi = noSearch) {
  const client = indexClient;
  const router = makeRouter(createMemoryHistory({ initialEntries: [url] }));
  const queries = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <IndexClientContext.Provider value={client}>
      <SearchApiContext.Provider value={api}>
        <QueryClientProvider client={queries}>
          <RouterProvider router={router} />
        </QueryClientProvider>
      </SearchApiContext.Provider>
    </IndexClientContext.Provider>,
  );
  return { router };
}

afterEach(cleanup);

describe("toPaperKey", () => {
  it("normalises what people paste", () => {
    expect(toPaperKey("https://doi.org/10.18653/v1/N19-1423")).toBe("doi:10.18653/v1/N19-1423");
    expect(toPaperKey("10.1145/3292500.3330701")).toBe("doi:10.1145/3292500.3330701");
    expect(toPaperKey("https://arxiv.org/abs/1706.03762v5")).toBe("arxiv:1706.03762v5");
    expect(toPaperKey("https://arxiv.org/pdf/1706.03762.pdf")).toBe("arxiv:1706.03762");
    expect(toPaperKey("1706.03762")).toBe("arxiv:1706.03762");
    expect(toPaperKey("W2963403868")).toBe("W2963403868");
    expect(toPaperKey("  oa:W1 ")).toBe("oa:W1");
    expect(toPaperKey("attention is all you need")).toBeNull();
  });
});

describe("citation rule", () => {
  it("is logarithmic and bounded", () => {
    expect(citationFraction(0)).toBe(0);
    expect(citationFraction(100_000)).toBeCloseTo(1);
    expect(citationFraction(10 ** 9)).toBe(1);
    expect(citationFraction(100)).toBeGreaterThan(citationFraction(10));
    expect([5, 1234, 56_789, 2_500_000].map(formatCount)).toEqual(["5", "1.2k", "57k", "2.5M"]);
  });
});

describe("paper page", () => {
  it("renders a paper read from the static index, with neighbours linking by key", async () => {
    const d = corpus.docs[42];
    if (d === undefined) throw new Error("fixture");
    renderAt(`/p/${paperKey(d)}`);
    const h1 = await screen.findByRole("heading", { level: 1, name: d.title });
    expect(h1).toBeTruthy();
    expect(await screen.findByText(/^600 papers\. Index 1, built/)).toBeTruthy();
    if (d.abstract) expect(screen.getByText(d.abstract)).toBeTruthy();
    const refs = screen.getByRole("region", { name: "References" });
    for (const link of within(refs).queryAllByRole("link")) {
      expect(link.getAttribute("href")).toMatch(/^\/p\/(oa:W|arxiv:|doi:|s2:)/);
    }
    expect(document.title).toBe(`${d.title} · RPDE`);
  });

  it("resolves DOI keys with slashes through the splat route", async () => {
    const d = corpus.docs.find((x) => x.doi !== "" && x.openalexId > 0);
    if (d === undefined) throw new Error("fixture");
    renderAt(`/p/doi:${d.doi}`);
    expect(await screen.findByRole("heading", { level: 1, name: d.title })).toBeTruthy();
  });

  it("flags retracted papers", async () => {
    const d = corpus.docs[13];
    if (d === undefined) throw new Error("fixture");
    renderAt(`/p/${paperKey(d)}`);
    expect((await screen.findByRole("note")).textContent).toMatch(/retracted/i);
  });

  it("shows a not-found page for unknown keys", async () => {
    renderAt("/p/oa:W1");
    expect(await screen.findByText("We couldn't find that paper.")).toBeTruthy();
  });

  it("sends ids from the home box to the paper page, and text to search", async () => {
    const d = corpus.docs[42];
    if (d === undefined) throw new Error("fixture");
    const { router } = renderAt("/");
    const box = await screen.findByLabelText(/Search papers, or paste a DOI/);
    fireEvent.change(box, { target: { value: `https://openalex.org/W${d.openalexId}` } });
    fireEvent.submit(box);
    await waitFor(() => expect(router.state.location.pathname).toMatch(/^\/p\//));
    expect(await screen.findByRole("heading", { level: 1, name: d.title })).toBeTruthy();

    const header = await screen.findByLabelText(/Search papers, or paste a DOI/);
    fireEvent.change(header, { target: { value: "  graph   neural " } });
    fireEvent.submit(header);
    await waitFor(() => expect(router.state.location.pathname).toBe("/search"));
    expect(router.state.location.search).toEqual({ q: "graph   neural" });
  });
});

// ---- search ---------------------------------------------------------------------------------

describe("search URL state", () => {
  it("keeps only valid values and leaves defaults out", () => {
    expect(
      validateSearchState({
        q: "x",
        year_min: "2022",
        year_max: 2019,
        field: ["17", 17, "nope", 0, 300],
        oa: "true",
        type: "poster",
        sort: "relevance",
        page: "1",
        explain: "false",
      }),
    ).toEqual({ q: "x", year_min: 2019, year_max: 2022, field: [17], oa: true });
    expect(validateSearchState({ q: "x", sort: "recent", page: 3, type: "preprint" })).toEqual({
      q: "x",
      sort: "recent",
      page: 3,
      type: "preprint",
    });
    expect(validateSearchState({ q: "x", page: 11 })).toEqual({ q: "x" });
    expect(validateSearchState({}).q).toBe("");
    expect(validateSearchState({ q: "y".repeat(900) }).q).toHaveLength(500);
  });

  it("builds the API query", () => {
    const qs = new URLSearchParams(
      toApiQuery({ q: " bert ", field: [17, 3], year_min: 2018, oa: true, page: 2, explain: true }),
    );
    expect(qs.get("q")).toBe("bert");
    expect(qs.get("mode")).toBe("standard"); // quick would leave out the learned ranker
    expect(qs.get("size")).toBe("20");
    expect(qs.getAll("field")).toEqual(["17", "3"]);
    expect(qs.get("year_min")).toBe("2018");
    expect(qs.has("year_max")).toBe(false);
    expect(qs.get("oa")).toBe("true");
    expect(qs.get("page")).toBe("2");
    expect(qs.get("explain")).toBe("true");
  });
});

describe("highlight", () => {
  const terms = (q: string) => new Set(analyzeQuery(q));
  const marked = (text: string, q: string) =>
    highlight(text, terms(q))
      .filter((x) => x.hit)
      .map((x) => x.text);

  it("marks every inflection the index matched, and nothing else", () => {
    expect(marked("Retrieving documents with dense retrieval and retrievers", "retrieval")).toEqual(
      ["Retrieving", "retrieval", "retrievers"],
    );
    expect(marked("The Transformer architecture", "the transformers")).toEqual(["Transformer"]);
  });

  it("marks compounds whole and keeps the text intact", () => {
    const text = "A U-Net for GPT-4 outputs, naïvely";
    expect(marked(text, "unet gpt-4 naive")).toEqual(["U-Net", "GPT-4", "naïvely"]);
    expect(
      highlight(text, terms("unet"))
        .map((x) => x.text)
        .join(""),
    ).toBe(text);
  });

  it("handles empty input and no terms", () => {
    expect(highlight("", terms("x"))).toEqual([]);
    expect(highlight("abc", new Set())).toEqual([{ text: "abc", hit: false }]);
  });
});

describe("search API client", () => {
  it("turns problem documents into friendly errors", async () => {
    const fetchMock = vi.fn(async () =>
      Response.json(
        { type: "about:blank", title: "Invalid request", status: 400, detail: "q is required" },
        { status: 400 },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);
    try {
      const err = await httpSearchApi("q=").catch((e: unknown) => e);
      expect(err).toBeInstanceOf(SearchError);
      expect((err as SearchError).friendly).toBe("q is required");
      expect(new SearchError(429, "Too many requests", null).friendly).toMatch(/Wait a moment/);
      expect(new SearchError(500, "Internal error", "stack trace").friendly).not.toMatch(/stack/);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("explains degraded results in plain words", () => {
    expect(degradedNotes(["dense_budget", "ltr"], false)).toEqual([
      expect.stringMatching(/today's free limit/),
    ]);
    expect(degradedNotes([], true)).toEqual([expect.stringMatching(/stopped early/)]);
    expect(degradedNotes(["hot_set", "features"], false)).toHaveLength(1);
  });
});

describe("search page", () => {
  const fixtureDoc = (i: number) => {
    const d = corpus.docs[i];
    if (d === undefined) throw new Error("fixture");
    return d;
  };
  const p42 = fixtureDoc(42);
  const p13 = fixtureDoc(13);

  async function docOf(d: typeof p42): Promise<number> {
    const doc = await (await indexClient()).papers.resolve(paperKey(d));
    if (doc === null) throw new Error("fixture key");
    return doc;
  }

  async function fakeApi(over: Partial<SearchResponse> = {}): Promise<{
    api: SearchApi;
    calls: string[];
  }> {
    const [a, b] = [await docOf(p42), await docOf(p13)];
    const calls: string[] = [];
    const api: SearchApi = async (query) => {
      calls.push(query);
      const qs = new URLSearchParams(query);
      const page = Number(qs.get("page") ?? 1);
      return {
        index_version: 1,
        query: {
          raw: qs.get("q") ?? "",
          class: "keyword",
          terms: analyzeQuery(p42.title),
          warnings: [],
        },
        degraded: ["dense_budget"],
        partial: false,
        pool: 45,
        page,
        size: 20,
        results: [
          {
            doc: a,
            is_new: false,
            card: null,
            explain: {
              pinned: false,
              lex_rank: 1,
              dense_rank: null,
              delta_rank: null,
              rrf: 0.0164,
            },
          },
          { doc: b, is_new: false, card: null },
          {
            doc: 2 ** 31 + 4,
            is_new: true,
            card: {
              title: "A brand new paper",
              authors: ["Ada Lovelace"],
              n_authors: 1,
              venue: "",
              year: 2026,
              cites: 0,
              snippet: "Fresh results.",
              is_oa: true,
              retracted: false,
              url: "https://doi.org/10.5555/new",
            },
          },
          { doc: 999_999, is_new: false, card: null },
        ],
        facets: {
          year: [
            [2020, 3],
            [2018, 1],
          ],
          field: [
            [1, 3],
            [5, 1],
          ],
        },
        ...over,
      };
    };
    return { api, calls };
  }

  it("maps base cards from the static index and new papers from the response", async () => {
    const { api } = await fakeApi();
    const r = await runSearch(api, indexClient, { q: "x" });
    expect(r.hits.map((h) => h.rank)).toEqual([1, 2, 3, 4]);
    expect(r.hits[0]?.key).toBe(paperKey(p42));
    expect(r.hits[0]?.paper?.title).toBe(p42.title);
    expect(r.hits[1]?.paper?.retracted).toBe(true);
    expect(r.hits[2]).toMatchObject({ isNew: true, key: null, url: "https://doi.org/10.5555/new" });
    expect(r.hits[3]?.paper).toBeNull(); // a doc id past the index: no card, no crash
    expect(r.missingCards).toBe(true);
  });

  it("shows rows as their cards arrive, and never lets the early answer replace the final", async () => {
    const { api: base } = await fakeApi();
    // The early keyword-only answer arrives just before the final one.
    const api: SearchApi = async (query, signal, onPartial) => {
      const final = await base(query, signal);
      onPartial?.({ ...final, degraded: ["dense_pending"] });
      return final;
    };
    const seen: { early: boolean; loading: boolean; rows: (string | null)[] }[] = [];
    const r = await runSearch(api, indexClient, { q: "x" }, undefined, (p) =>
      seen.push({
        early: p.response.degraded.includes("dense_pending"),
        loading: p.loading,
        rows: p.hits.map((h) => (h.loading ? "…" : (h.paper?.title ?? null))),
      }),
    );
    // Final answer: placeholders first (the new paper's card is inline; a doc id past the
    // index is never read, so it is unavailable at once, not loading), then the cards.
    const finals = seen.filter((s) => !s.early);
    expect(finals[0]).toMatchObject({ loading: true, rows: ["…", "…", "A brand new paper", null] });
    expect(finals.at(-1)?.loading).toBe(false);
    // Nothing from the early answer is shown once the final one has started.
    const firstFinal = seen.findIndex((s) => !s.early);
    expect(seen.slice(firstFinal).every((s) => !s.early)).toBe(true);
    expect(r.loading).toBe(false);
    expect(r.hits.every((h) => !h.loading)).toBe(true);
  });

  it("renders results with highlights, notes, filters and pages", async () => {
    const { api, calls } = await fakeApi();
    const { router } = renderAt(`/search?q=${encodeURIComponent(p42.title)}&explain=true`, api);
    const link = await screen.findByRole("link", { name: /^1\.\s*\S/ });
    expect(link.getAttribute("href")).toBe(`/p/${paperKey(p42)}`);
    expect(link.querySelectorAll("mark").length).toBeGreaterThan(0);
    expect(screen.getByText(/today's free limit/)).toBeTruthy();
    expect(screen.getByText(/Details for some results could not be loaded/)).toBeTruthy();
    expect(screen.getByText("New this week")).toBeTruthy();
    expect(
      screen
        .getByRole("link", { name: /A brand new paper.*opens the source site/ })
        .getAttribute("href"),
    ).toBe("https://doi.org/10.5555/new");
    expect(screen.getByText(/keyword #1/)).toBeTruthy();
    expect(document.title).toBe(`${p42.title} · RPDE search`);

    // Field facets are labelled from the manifest.
    const fieldBox = await screen.findByRole("checkbox", { name: /Computer Science/ });
    fireEvent.click(fieldBox);
    await waitFor(() => expect(router.state.location.search).toMatchObject({ field: [1] }));
    await waitFor(() => expect(calls.at(-1)).toContain("field=1"));

    // Pager: 45 results = 3 pages; going to page 2 keeps the filters.
    const nav = screen.getByRole("navigation", { name: "Result pages" });
    fireEvent.click(within(nav).getByRole("link", { name: "2" }));
    await waitFor(() =>
      expect(router.state.location.search).toMatchObject({ page: 2, field: [1] }),
    );
    // Changing a filter returns to page 1.
    fireEvent.click(screen.getByRole("checkbox", { name: "Open access only" }));
    await waitFor(() =>
      expect(router.state.location.search).toEqual(expect.not.objectContaining({ page: 2 })),
    );
    expect(router.state.location.search).toMatchObject({ oa: true, field: [1] });
  });

  it("shows an empty state and a friendly error", async () => {
    const { api } = await fakeApi({ pool: 0, results: [], facets: { year: [], field: [] } });
    renderAt("/search?q=zzzz&year_min=2020", api);
    expect(await screen.findByText("No papers found")).toBeTruthy();
    expect(screen.getByText(/Remove a filter/)).toBeTruthy();
    cleanup();

    renderAt("/search?q=boom", async () => {
      throw new SearchError(503, "Search index unavailable", null);
    });
    expect((await screen.findByRole("alert")).textContent).toMatch(/temporarily unavailable/);
  });

  it("asks for a query when there is none", async () => {
    renderAt("/search");
    expect(await screen.findByText("What are you looking for?")).toBeTruthy();
  });
});
