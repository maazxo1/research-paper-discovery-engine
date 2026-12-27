/**
 * Accessibility of every page and state (doc 13, WCAG 2.2 AA). Automatic checks find about half
 * of all problems, so keyboard use, focus, zoom and structure are tested as well.
 */
import { readFile } from "node:fs/promises";
import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

const fixture = async (): Promise<Record<"paper42" | "withDoi", { key: string; title: string }>> =>
  JSON.parse(await readFile(new URL(".fixture-expect.json", import.meta.url), "utf8"));

const settled = (page: Page) =>
  page.evaluate(() =>
    Promise.all(document.getAnimations().map((a) => a.finished.catch(() => null))),
  );

/** Every state a visitor can meet, and what shows that it is there. */
async function states(): Promise<{ name: string; open: (page: Page) => Promise<void> }[]> {
  const { paper42 } = await fixture();
  const at = (path: string, heading: RegExp | string) => async (page: Page) => {
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1, name: heading })).toBeAttached();
  };
  return [
    { name: "home", open: at("/", /.+/) },
    { name: "empty search", open: at("/search", "What are you looking for?") },
    {
      name: "results",
      open: async (page) => {
        await page.goto("/search?q=language+models");
        await expect(page.getByRole("main").getByRole("listitem").first()).toBeVisible();
      },
    },
    { name: "no results", open: at("/search?q=zzzzqqqq+xxyyzz", /.+/) },
    { name: "paper", open: at(`/p/${paper42.key}`, paper42.title) },
    { name: "unknown paper", open: at("/p/oa:W999999999999", "We couldn't find that paper.") },
    { name: "citation map", open: at(`/graph/${paper42.key}`, paper42.title) },
    { name: "deep search", open: at("/deep", "Deep Search") },
    { name: "empty library", open: at("/library", "Your library") },
    { name: "search tips", open: at("/help", "Search tips") },
    { name: "data sources", open: at("/about/data", "Data sources") },
    { name: "status", open: at("/status", "Status") },
    { name: "unknown page", open: at("/nowhere", "There's nothing on this shelf.") },
  ];
}

test("every page and state passes the automatic checks, whatever their weight", async ({
  page,
}) => {
  test.slow();
  for (const { name, open } of await states()) {
    await open(page);
    await settled(page);
    // Results off screen are not laid out yet, and their estimated places overlap the pager.
    await page.evaluate(() => {
      for (const e of document.querySelectorAll<HTMLElement>("main li"))
        e.style.contentVisibility = "visible";
    });
    const { violations } = await new AxeBuilder({ page })
      .withTags([
        "wcag2a",
        "wcag2aa",
        "wcag21a",
        "wcag21aa",
        "wcag22a",
        "wcag22aa",
        "best-practice",
      ])
      .analyze();
    expect
      .soft(
        violations.map(
          (v) =>
            `${v.id}: ${v.nodes
              .map((n) => n.target.join(" "))
              .slice(0, 4)
              .join(" | ")}`,
        ),
        name,
      )
      .toEqual([]);
  }
});

for (const fonts of ["web fonts", "fallback fonts"]) {
  test(`nothing is cut off or scrolls sideways at 400% zoom (${fonts})`, async ({ page }) => {
    // Until the web fonts arrive, or if they never do, text is set in whatever the computer has.
    // A wide font stands in for the worst case, so the test does not depend on this one's fonts.
    if (fonts === "fallback fonts") {
      await page.route(/\.woff2?$/, (r) => r.abort());
      await page.route(/\.css$/, async (r) => {
        const response = await r.fetch();
        const body = (await response.text()).replaceAll(/"?Segoe UI"?/g, "Verdana");
        await r.fulfill({ response, body });
      });
    }
    // WCAG 1.4.10: 1280 pixels at 400% are 320.
    await page.setViewportSize({ width: 320, height: 640 });
    for (const { name, open } of await states()) {
      await open(page);
      const wide = await page.evaluate(() => {
        const w = document.documentElement.clientWidth;
        if (document.documentElement.scrollWidth <= w) return [];
        return [...document.querySelectorAll("body *")]
          .filter((e) => e.getBoundingClientRect().right > w + 1)
          .slice(0, 3)
          .map((e) => `${e.tagName} ${e.className} ${e.textContent?.slice(0, 40)}`);
      });
      expect.soft(wide, name).toEqual([]);
    }
  });
}

test("every keyboard stop is visible, marked, named and large enough", async ({ page }) => {
  test.slow();
  for (const { name, open } of (await states()).filter((s) =>
    ["home", "results", "paper", "deep search", "empty library", "citation map"].includes(s.name),
  )) {
    await open(page);
    await settled(page);
    const problems: string[] = [];
    let stops = 0;
    for (let i = 0; i < 60; i++) {
      await page.keyboard.press("Tab");
      const stop = await page.evaluate(() => {
        const e = document.activeElement;
        if (e === null || e === document.body) return null;
        const r = e.getBoundingClientRect();
        const s = getComputedStyle(e);
        const x = Math.min(Math.max(r.left + r.width / 2, 0), innerWidth - 1);
        const y = Math.min(Math.max(r.top + Math.min(r.height / 2, 20), 0), innerHeight - 1);
        const top = document.elementFromPoint(x, y);
        const label = `${e.tagName} "${(e.getAttribute("aria-label") ?? e.textContent ?? "").trim().slice(0, 40)}"`;
        return {
          label,
          again: e.hasAttribute("data-seen"),
          seen: e.setAttribute("data-seen", ""),
          onScreen: r.bottom > 0 && r.top < innerHeight && r.width > 0,
          covered:
            top !== null && !e.contains(top) && !top.contains(e) && top.closest("label") === null,
          marked: (s.outlineStyle !== "none" && s.outlineWidth !== "0px") || s.boxShadow !== "none",
          // Links inside a sentence may be smaller (WCAG 2.5.8).
          small: r.height < 24 && s.display !== "inline" && e.closest("label") === null,
        };
      });
      if (stop === null || stop.again) break;
      stops++;
      if (!stop.onScreen) problems.push(`${stop.label} is off screen`);
      else if (stop.covered) problems.push(`${stop.label} is covered`);
      if (!stop.marked) problems.push(`${stop.label} shows no focus`);
      if (stop.small) problems.push(`${stop.label} is under 24 px high`);
    }
    expect.soft(stops, `${name}: keyboard stops`).toBeGreaterThan(3);
    expect.soft(problems, name).toEqual([]);
  }
});

test("a page change moves the focus to the content and announces the title", async ({ page }) => {
  await page.goto("/search?q=language+models");
  const first = page.getByRole("main").getByRole("heading", { level: 2 }).getByRole("link").first();
  // The link starts with the result's number.
  const title = ((await first.textContent()) ?? "").replace(/^\s*\d+\.\s*/, "").trim();
  await first.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(title);
  await expect(page.locator("#main")).toBeFocused();
  await expect(page.getByRole("status").filter({ hasText: title })).toBeAttached();
  // The next stop is the first one of the new page's content.
  await page.keyboard.press("Tab");
  expect(await page.evaluate(() => document.activeElement?.closest("main") !== null)).toBe(true);
});

test("the skip link jumps over the header", async ({ page }) => {
  await page.goto("/about/data");
  await page.keyboard.press("Tab");
  const skip = page.getByRole("link", { name: "Skip to content" });
  await expect(skip).toBeFocused();
  await expect(skip).toBeInViewport();
  await page.keyboard.press("Enter");
  await page.keyboard.press("Tab");
  expect(await page.evaluate(() => document.activeElement?.closest("main") !== null)).toBe(true);
});

test("headings and landmarks give the page its outline", async ({ page }) => {
  for (const { name, open } of await states()) {
    await open(page);
    const levels = await page
      .getByRole("heading")
      .evaluateAll((hs) => hs.map((h) => Number(h.tagName.slice(1))));
    expect
      .soft(
        levels.filter((l) => l === 1),
        `${name}: one h1`,
      )
      .toHaveLength(1);
    const jumps = levels.filter((l, i) => i > 0 && l > (levels[i - 1] as number) + 1);
    expect.soft(jumps, `${name}: no level is skipped`).toEqual([]);
    for (const role of ["banner", "main", "contentinfo"] as const) {
      await expect.soft(page.getByRole(role), `${name}: ${role}`).toHaveCount(1);
    }
  }
});

test("no motion for visitors who ask for none", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/search?q=language+models");
  await expect(page.getByRole("main").getByRole("listitem").first()).toBeVisible();
  const moving = await page.evaluate(
    () =>
      document.getAnimations().filter((a) => {
        const t = a.effect?.getComputedTiming();
        return Number(t?.duration ?? 0) > 50 || t?.iterations === Number.POSITIVE_INFINITY;
      }).length,
  );
  expect(moving).toBe(0);
});
