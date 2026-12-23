// @vitest-environment jsdom
import { memorySource } from "@rpde/index-access";
import { buildIndex } from "@rpde/index-builder";
import { fixtureCorpus } from "@rpde/index-builder/fixture";
import { paperKey, paths } from "@rpde/index-format";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createMemoryHistory, RouterProvider } from "@tanstack/react-router";
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { citationFraction, formatCount } from "../src/components/CitationRule.js";
import { IndexClientContext } from "../src/context.js";
import { createIndexClient } from "../src/lib/index-client.js";
import { makeRouter } from "../src/router.js";
import { toPaperKey } from "../src/routes/Home.js";

const corpus = fixtureCorpus();
const built = buildIndex(corpus, {
  indexVersion: 1,
  builtAt: "2026-12-23T00:00:00Z",
  gitSha: "test",
  snapshot: "fixture",
  skipRecallGate: true,
});
const files = [
  ...built.files,
  { path: paths.manifest, bytes: new TextEncoder().encode(JSON.stringify(built.manifest)) },
];

function renderAt(url: string) {
  const client = createIndexClient(memorySource(files));
  const router = makeRouter(createMemoryHistory({ initialEntries: [url] }));
  const queries = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <IndexClientContext.Provider value={client}>
      <QueryClientProvider client={queries}>
        <RouterProvider router={router} />
      </QueryClientProvider>
    </IndexClientContext.Provider>,
  );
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
    expect(await screen.findByText(/index v1 · 600 papers/)).toBeTruthy();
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

  it("shows the lookup form on the home page", async () => {
    renderAt("/");
    expect(await screen.findByLabelText(/Look up by DOI, arXiv or OpenAlex id/)).toBeTruthy();
  });
});
