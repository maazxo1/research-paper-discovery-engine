/**
 * Deep Search in a real browser (doc 16). Retrieval, fusion and citations run on the fixture
 * index; the three model calls are answered here, so no neurons are spent.
 */
import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

const QUESTION = "how do language models learn from very long documents";

/** Answers the Worker's model calls. `grade` may be held back to look at a run in progress. */
async function models(page: Page, opts: { hold?: Promise<void>; refuse?: number } = {}) {
  await page.route("**/v1/deep/plan", (r) =>
    opts.refuse
      ? r.fulfill({ status: opts.refuse, json: { title: "Too many requests" } })
      : r.fulfill({
          json: { run_token: "t", queries: ["language model", "neural network"], degraded: [] },
        }),
  );
  await page.route("**/v1/deep/grade", async (r) => {
    const { papers } = r.request().postDataJSON() as { papers: unknown[] };
    await opts.hold;
    await r.fulfill({ json: { scores: papers.map((_, i) => 3 - i * 0.2), degraded: [] } });
  });
  await page.route("**/v1/deep/explain", (r) => {
    const { papers } = r.request().postDataJSON() as { papers: unknown[] };
    return r.fulfill({
      json: { reasons: papers.map(() => "Trains on whole documents."), degraded: [] },
    });
  });
}

const expectSound = async (page: Page) => {
  await page.evaluate(() =>
    Promise.all(document.getAnimations().map((a) => a.finished.catch(() => null))),
  );
  const { violations } = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"])
    .analyze();
  expect(
    violations
      .filter((v) => v.impact === "serious" || v.impact === "critical")
      .map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`),
  ).toEqual([]);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    ),
    "page overflows horizontally",
  ).toBeLessThanOrEqual(0);
};

test("a run from the results page: early list, grades, reasons, and still there after a visit", async ({
  page,
}, info) => {
  let release = () => {};
  await models(page, { hold: new Promise((r) => (release = r)) });
  // As when Deep Search is switched on for the site.
  await page.route("**/v1/search/rank?*", async (r) => {
    const res = await r.fetch();
    await r.fulfill({ response: res, json: { ...(await res.json()), deep_search: true } });
  });
  await page.goto(`/search?q=${encodeURIComponent(QUESTION)}`);
  await page.getByRole("link", { name: "Try Deep Search" }).click();
  await expect(page).toHaveURL(/\/deep\?q=/);
  await expect(page.getByLabel("Your question")).toHaveValue(QUESTION);
  await expectSound(page);

  // Nothing runs until asked: a visitor has only a few runs a day.
  await page.getByRole("button", { name: "Start Deep Search" }).click();
  await expect(page.getByText(/^Reading abstracts: 0 of \d+…$/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeFocused();
  const rows = page.locator("[data-flip-key]");
  expect(await rows.count()).toBeGreaterThan(5);
  await expect(page.getByRole("link", { name: "neural network", exact: true })).toBeVisible();

  release();
  await expect(page.getByText(/^Done\. \d+ papers found, \d+ read closely\.$/)).toBeVisible();
  await expect(rows.first()).toContainText("Strong match");
  await expect(rows.first()).toContainText("Trains on whole documents.");
  await expectSound(page);
  if (!process.env.CI) await page.screenshot({ path: info.outputPath("deep.png"), fullPage: true });

  await rows.first().getByRole("link").first().click();
  await expect(page).toHaveURL(/\/p\//);
  await page.goBack();
  await expect(page.getByText(/^Done\./)).toBeVisible();
});

test("a run can be stopped and keeps its list", async ({ page }) => {
  await models(page, { hold: new Promise(() => {}) });
  await page.goto(`/deep?q=${encodeURIComponent(QUESTION)}`);
  await page.getByRole("button", { name: "Start Deep Search" }).click();
  await expect(page.getByText(/^Reading abstracts/)).toBeVisible();
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(page.getByText("Stopped. These are the papers found so far.")).toBeVisible();
  expect(await page.locator("[data-flip-key]").count()).toBeGreaterThan(5);
  await expect(page.getByRole("button", { name: "Search again" })).toBeVisible();
});

test("a refused run says why and offers the standard search", async ({ page }) => {
  await models(page, { refuse: 429 });
  await page.goto(`/deep?q=${encodeURIComponent(QUESTION)}`);
  await page.getByRole("button", { name: "Start Deep Search" }).click();
  await expect(page.getByRole("alert")).toContainText("three deep searches");
  await page.getByRole("link", { name: "Use the standard search" }).click();
  await expect(page).toHaveURL(/\/search\?q=/);
});
