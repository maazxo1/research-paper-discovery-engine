import { readFile } from "node:fs/promises";
import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

const fixture = async (): Promise<Record<"paper42" | "withDoi", { key: string; title: string }>> =>
  JSON.parse(await readFile(new URL(".fixture-expect.json", import.meta.url), "utf8"));

const settled = (page: Page) =>
  page.evaluate(() =>
    Promise.all(document.getAnimations().map((a) => a.finished.catch(() => null))),
  );

const saveButton = (page: Page) =>
  page
    .getByRole("main")
    .getByRole("button", { name: /^Save to library/ })
    .first();

async function savePaper(page: Page, key: string): Promise<void> {
  await page.goto(`/p/${key}`);
  await saveButton(page).click();
  await expect(saveButton(page)).toHaveAttribute("aria-pressed", "true");
}

test("a visitor saves papers, sorts them, takes notes and exports them", async ({ page }) => {
  const workerCalls: string[] = [];
  page.on("request", (r) => {
    if (new URL(r.url()).pathname.startsWith("/v1/")) workerCalls.push(r.url());
  });
  const { paper42, withDoi } = await fixture();
  await page.goto("/library");
  await expect(page.getByText("Nothing saved yet.")).toBeVisible();

  await savePaper(page, paper42.key);
  await savePaper(page, withDoi.key);
  await page.getByRole("link", { name: /^Library/ }).click();
  const row = page.getByRole("listitem").filter({ hasText: paper42.title }).first();
  await expect(row).toBeVisible();

  // A collection and a note, both still there after a reload.
  await page.getByRole("textbox", { name: "New collection" }).fill("Reading group");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Reading group" })).toBeVisible();
  await page.getByRole("link", { name: /^All papers/ }).click();
  await row.getByText("Collections", { exact: false }).first().click();
  await row.getByRole("checkbox", { name: "Reading group" }).check();
  await row.getByRole("button", { name: /^Add a note/ }).click();
  await row.getByRole("textbox").fill("Compare with the baseline");
  await row.getByRole("textbox").blur();
  await page.reload();
  await expect(row.getByRole("textbox")).toHaveValue("Compare with the baseline");
  await page.getByRole("link", { name: /^Reading group/ }).click();
  await expect(page.getByRole("link", { name: paper42.title })).toBeVisible();
  await expect(page.getByRole("link", { name: withDoi.title })).toHaveCount(0);

  await page.getByRole("link", { name: /^All papers/ }).click();
  await expect(page.getByRole("heading", { name: "You may also want" })).toBeVisible();
  await settled(page);
  const { scroll, client } = await page.evaluate(() => ({
    scroll: document.documentElement.scrollWidth,
    client: document.documentElement.clientWidth,
  }));
  expect(scroll, "page overflows horizontally").toBeLessThanOrEqual(client);
  if (!process.env.CI)
    await page.screenshot({
      path: `test-results/library-${test.info().project.name}.png`,
      fullPage: true,
    });
  const axe = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"])
    .analyze();
  expect(axe.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target).join()}`)).toEqual([]);

  const downloading = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export BibTeX" }).click();
  const file = await downloading;
  expect(file.suggestedFilename()).toBe("rpde-library.bib");
  const bib = await readFile(await file.path(), "utf8");
  expect(bib.match(/^@/gm)).toHaveLength(2);
  expect(bib).toContain("doi = {");

  // Removing, and taking it back with its note.
  await row.getByRole("button", { name: /^Remove/ }).click();
  await expect(row).toHaveCount(0);
  await page.getByRole("button", { name: "Undo" }).click();
  await expect(row.getByRole("textbox")).toHaveValue("Compare with the baseline");

  expect(workerCalls, "the library needs no server").toEqual([]);
});

test("saving in one tab shows in another", async ({ page, context }) => {
  const { paper42 } = await fixture();
  const other = await context.newPage();
  await other.goto("/library");
  await expect(other.getByText("Nothing saved yet.")).toBeVisible();
  await savePaper(page, paper42.key);
  await expect(other.getByRole("link", { name: paper42.title })).toBeVisible();
});

test("a search result can be saved, and its export has the full details", async ({ page }) => {
  await page.goto("/search?q=language+models");
  await expect(saveButton(page)).toBeVisible();
  await saveButton(page).click();
  await expect(saveButton(page)).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("link", { name: /^Library/ }).click();
  const downloading = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export RIS" }).click();
  const ris = await readFile(await (await downloading).path(), "utf8");
  expect(ris).toMatch(/^TY {2}- /);
  expect(ris).toMatch(/^AU {2}- /m);
  expect(ris).toMatch(/^UR {2}- https:\/\//m);
});
