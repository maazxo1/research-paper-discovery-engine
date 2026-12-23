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
  await expect(page.getByText(/index v1 · 600 papers/)).toBeVisible();
  await settled(page);
  await expectNoHorizontalOverflow(page);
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

test("lookup by keyboard, and not-found for unknown ids", async ({ page }) => {
  await page.goto("/");
  await settled(page);
  await expectNoHorizontalOverflow(page);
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

test("search filters and paging live in the URL", async ({ page }) => {
  await page.goto("/search?q=learning");
  await expect(page.getByRole("navigation", { name: "Result pages" })).toBeVisible();
  await page
    .getByRole("navigation", { name: "Result pages" })
    .getByRole("link", { name: "2" })
    .click();
  await expect(page).toHaveURL(/page=2/);
  // Phones fold the filters behind a "Refine" button; desktops show them.
  const refine = page.getByRole("button", { name: /Refine/ });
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
