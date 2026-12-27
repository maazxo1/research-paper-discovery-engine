import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

/** Must match playwright.config.ts. */
const TOKEN = "e2e-status-token-0123456789abcdef";

const expectSound = async (page: Page) => {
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

test("the footer leads to the data sources and their terms", async ({ page }, info) => {
  await page.goto("/");
  await page.getByRole("link", { name: "All data sources and credits" }).click();
  await expect(page).toHaveURL(/\/about\/data$/);
  await expect(page.getByRole("heading", { level: 1, name: "Data sources" })).toBeVisible();
  for (const name of ["OpenAlex", "arXiv", "Retraction Watch", "LitSearch", "S2ORC"]) {
    await expect(page.getByRole("main").getByRole("heading", { name })).toBeVisible();
  }
  await expect(page.getByText("The index holds 600 papers")).toBeVisible();
  await expectSound(page);
  if (!process.env.CI)
    await page.screenshot({ path: info.outputPath("data-sources.png"), fullPage: true });
});

test("the status page asks for its token, refuses a wrong one and forgets it", async ({
  page,
}, info) => {
  await page.goto("/status");
  await expectSound(page);
  const field = page.getByLabel("Status token");
  await field.fill("not-the-token");
  await page.getByRole("button", { name: "Open" }).click();
  await expect(page.getByRole("alert")).toHaveText("That token was not accepted.");

  await field.fill(TOKEN);
  await page.getByRole("button", { name: "Open" }).click();
  await expect(page.getByRole("heading", { name: "Free AI allowance used today" })).toBeVisible();
  await expect(page.getByText("Refining results")).toBeVisible();
  await expect(page.getByText("Has not run yet.")).toBeVisible();
  await expectSound(page);
  if (!process.env.CI)
    await page.screenshot({ path: info.outputPath("status.png"), fullPage: true });

  await page.reload(); // same tab: still signed in
  await expect(page.getByRole("heading", { name: "Index" })).toBeVisible();
  await page.getByRole("button", { name: "Forget token" }).click();
  await expect(field).toBeVisible();
  await page.reload();
  await expect(field).toBeVisible();
});
