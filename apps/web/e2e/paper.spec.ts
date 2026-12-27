import { readFileSync } from "node:fs";
import { join } from "node:path";
import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

interface Paper {
  key: string;
  doi: string;
  title: string;
}
const fixture = (): Record<"paper42" | "withDoi", Paper> =>
  JSON.parse(readFileSync(join(import.meta.dirname, ".fixture-expect.json"), "utf8"));

type Page = import("@playwright/test").Page;

/** Waits for entrance animations, so screenshots show the settled page. */
const settled = (page: Page) =>
  page.evaluate(() =>
    Promise.all(document.getAnimations().map((a) => a.finished.catch(() => null))),
  );

/** Nothing may be wider than the viewport (no sideways scrolling on phones). */
const expectNoHorizontalOverflow = async (page: Page) => {
  const { scroll, client } = await page.evaluate(() => ({
    scroll: document.documentElement.scrollWidth,
    client: document.documentElement.clientWidth,
  }));
  expect(scroll, "page overflows horizontally").toBeLessThanOrEqual(client);
};

const seriousViolations = async (page: import("@playwright/test").Page) =>
  (
    await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze()
  ).violations
    .filter((v) => v.impact === "serious" || v.impact === "critical")
    .map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`);

test("paper page renders from static files and links neighbours by key", async ({ page }) => {
  const { paper42 } = fixture();
  const workerCalls: string[] = [];
  page.on("request", (r) => {
    if (new URL(r.url()).pathname.startsWith("/v1/")) workerCalls.push(r.url());
  });
  await page.goto(`/p/${paper42.key}`);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(paper42.title);
  await expect(page.getByText(/^600 papers\. Index 1, built/)).toBeVisible();
  await settled(page);
  await expectNoHorizontalOverflow(page);
  if (!process.env.CI)
    await page.screenshot({
      path: `test-results/paper-${test.info().project.name}.png`,
      fullPage: true,
    });
  const first = page.getByRole("region", { name: "Cited by" }).getByRole("link").first();
  if ((await first.count()) > 0) {
    const href = await first.getAttribute("href");
    expect(href).toMatch(/^\/p\/(oa:W|arxiv:|doi:|s2:)/);
    await first.click();
    await expect(page).toHaveURL(new RegExp(`${href}$`));
    await expect(page.getByRole("heading", { level: 1 })).not.toHaveText(paper42.title);
  }
  // ADR-025: the paper page costs the Worker nothing.
  expect(workerCalls).toEqual([]);
});

test("DOI keys work as deep links", async ({ page }) => {
  const { withDoi } = fixture();
  await page.goto(`/p/doi:${withDoi.doi}`);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(withDoi.title);
});

test("reading a paper: from a result to the free copy and back", async ({ page }) => {
  // Nothing outside this site is loaded in tests: every other host answers with a stub page.
  await page.route(/^https?:\/\/(?!127\.0\.0\.1|localhost)/, (r) =>
    r.fulfill({ contentType: "text/html", body: "<title>Full text</title>" }),
  );
  await page.goto("/search?q=language%20model&oa=true");
  const read = page.getByRole("link", { name: /^Read free/ }).first();
  await expect(read).toHaveAttribute("href", /^\/read\//);
  const key = ((await read.getAttribute("href")) as string).slice("/read/".length);
  await read.click();
  await expect(page).toHaveTitle("Full text");
  const external = page.url();
  await page.goBack(); // the forwarding page is not in the history
  await expect(page).toHaveURL(/\/search\?/);

  await page.goto(`/p/${key}`);
  await expect(page.getByRole("link", { name: /Read full paper/ })).toHaveAttribute(
    "href",
    external,
  );
  await page.goto("/read/oa:W1");
  await expect(page.getByText("We couldn't find that paper.")).toBeVisible();
});

test("lookup by keyboard, and not-found for unknown ids", async ({ page }) => {
  await page.goto("/");
  await settled(page);
  await expectNoHorizontalOverflow(page);
  if (!process.env.CI)
    await page.screenshot({ path: `test-results/home-${test.info().project.name}.png` });
  const box = page.getByLabel(/Search papers, or paste a DOI/);
  await expect(box).toBeFocused();
  await box.fill("W1");
  await box.press("Enter");
  await expect(page.getByText("We couldn't find that paper.")).toBeVisible();
});

test("search by keyboard: retrieval in the browser, ranking in the Worker", async ({ page }) => {
  const { paper42 } = fixture();
  const searches: string[] = [];
  page.on("request", (r) => {
    const u = new URL(r.url());
    if (u.pathname.startsWith("/v1/")) searches.push(u.pathname);
  });
  await page.goto("/");
  const box = page.getByLabel(/Search papers, or paste a DOI/);
  await box.fill(paper42.title);
  await box.press("Enter");
  await expect(page).toHaveURL(/\/search\?q=/);
  const hit = page.getByRole("link", {
    name: new RegExp(`^\\d+\\.\\s*${escapeRegExp(paper42.title)}`),
  });
  await expect(hit).toBeVisible();
  // The paper's own title words are highlighted.
  expect(await hit.locator("mark").count()).toBeGreaterThan(0);
  await settled(page);
  await expectNoHorizontalOverflow(page);
  if (!process.env.CI)
    await page.screenshot({
      path: `test-results/search-${test.info().project.name}.png`,
      fullPage: true,
    });
  // ADR-031: the browser reads the index itself; the Worker only embeds and ranks.
  expect([...new Set(searches)].sort()).toEqual(["/v1/search/embed", "/v1/search/rank"]);

  await hit.click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(paper42.title);
  await page.goBack();
  await expect(hit).toBeVisible();
});

test("a refined order moves rows without losing keyboard focus", async ({ page }) => {
  // The local Worker has no RERANK_KEY, so the token and the reranker answer are stubbed:
  // this checks the page's half of the contract (ADR-033), not the model. The stubbed
  // reranker answers only once the test has focused a row of the complete result list.
  let refined: number[] = [];
  let release: () => void = () => {};
  const focused = new Promise<void>((r) => {
    release = r;
  });
  let asked: () => void = () => {};
  const rerankAsked = new Promise<void>((r) => {
    asked = r;
  });
  await page.route(/\/v1\/search\/rank(\?|$)/, async (route) => {
    const res = await route.fetch();
    const body = await res.json();
    const docs: number[] = body.results.slice(0, 5).map((r: { doc: number }) => r.doc);
    refined = [...docs].reverse();
    await route.fulfill({
      response: res,
      json: { ...body, rerank_token: "v1.stub.sig", rerank_docs: docs },
    });
  });
  await page.route(/\/v1\/search\/rerank(\?|$)/, async (route) => {
    const sent = route.request().postDataJSON();
    expect(sent.rerank_token).toBe("v1.stub.sig");
    expect(sent.items).toHaveLength(5);
    asked();
    await focused;
    await route.fulfill({
      json: { order: refined, ce: refined.map(() => 0), alpha: 0.5, degraded: [] },
    });
  });
  await page.goto("/search?q=learning");
  await rerankAsked; // the list on screen is now the complete first page
  const rows = page.locator("[data-flip-key]");
  const first = await rows.first().getAttribute("data-flip-key");
  expect(first).toBe(String(refined.at(-1)));
  await rows.first().getByRole("link").first().focus();
  release();
  await expect(page.getByText("order refined")).toBeAttached();
  // The focused paper moved to the fifth slot, and focus went with it.
  await expect(rows.nth(4)).toHaveAttribute("data-flip-key", first ?? "");
  const active = await page.evaluate(
    () => document.activeElement?.closest("[data-flip-key]")?.getAttribute("data-flip-key") ?? null,
  );
  expect(active).toBe(first);
  await expect(rows.first().getByRole("link").first()).toHaveText(/^1\./);
});

test("search filters and paging live in the URL", async ({ page }) => {
  await page.goto("/search?q=learning");
  await expect(page.getByRole("navigation", { name: "Result pages" })).toBeVisible();
  await page
    .getByRole("navigation", { name: "Result pages" })
    .getByRole("link", { name: "2" })
    .click();
  await expect(page).toHaveURL(/page=2/);
  // Phones fold the filters behind a "Filters" button; desktops show them.
  const refine = page.getByRole("button", { name: /^Filters/ });
  if (await refine.isVisible()) {
    await refine.click();
    await expect(refine).toHaveAttribute("aria-expanded", "true");
  }
  await page.getByLabel("Sort").selectOption("recent");
  await expect(page).toHaveURL(/sort=recent/);
  await expect(page).not.toHaveURL(/page=2/);
  await page.getByLabel("Show ranking details").check();
  await expect(page.getByText(/index reads/)).toBeVisible();
});

test("citation map: drawn on a canvas, every paper reachable by keyboard", async ({ page }) => {
  const { paper42 } = fixture();
  await page.goto(`/p/${paper42.key}`);
  await page.getByRole("link", { name: /Citation map/ }).click();
  await expect(page).toHaveURL(/\/graph\//);
  const canvas = page.getByRole("img", { name: /Citation map of \d+ related papers/ });
  await expect(canvas).toHaveAttribute("data-nodes", /^[1-9]\d*$/);
  const nodes = Number(await canvas.getAttribute("data-nodes"));
  const list = page.getByRole("navigation", { name: "Papers in the map" });
  // The list carries every paper the canvas draws (the center is the heading).
  await expect(list.getByRole("link")).toHaveCount(await list.locator("a[data-doc]").count());
  expect(await list.locator("a[data-doc]").count()).toBeGreaterThanOrEqual(nodes - 1);
  // Keyboard: focusing a paper in the list highlights it (aria-current) and opens it.
  const first = list.getByRole("link").first();
  await first.focus();
  await expect(first).toHaveAttribute("aria-current", "true");
  const title = (await first.locator("span").last().textContent()) ?? "";
  await settled(page);
  await expectNoHorizontalOverflow(page);
  if (!process.env.CI)
    await page.screenshot({
      path: `test-results/graph-${test.info().project.name}.png`,
      fullPage: true,
    });
  expect(await seriousViolations(page)).toEqual([]);
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(title);
});

test("no serious accessibility violations (WCAG 2.2 AA)", async ({ page }) => {
  const { paper42 } = fixture();
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await settled(page);
  expect(await seriousViolations(page)).toEqual([]);
  await page.goto(`/p/${paper42.key}`);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(paper42.title);
  await settled(page);
  expect(await seriousViolations(page)).toEqual([]);
  await page.goto("/search?q=learning&explain=true");
  await expect(page.getByRole("navigation", { name: "Result pages" })).toBeVisible();
  await settled(page);
  expect(await seriousViolations(page)).toEqual([]);
});

/** Escapes a title for use inside a RegExp. */
function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
