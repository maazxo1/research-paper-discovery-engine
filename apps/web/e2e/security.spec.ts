import { expect, test } from "@playwright/test";

/** The policy must be there, and must not break any page (ADR-045). */
test("pages run under the content security policy without a violation", async ({ page }) => {
  await page.addInitScript(() => {
    const seen: string[] = [];
    Object.assign(window, { violations: seen });
    addEventListener("securitypolicyviolation", (e) =>
      seen.push(`${e.violatedDirective} ${e.blockedURI} ${e.sample}`),
    );
  });
  for (const path of [
    "/",
    "/search?q=language+models",
    "/about/data",
    "/status",
    "/deep",
    "/library",
  ]) {
    const res = await page.goto(path);
    const policy = res?.headers()["content-security-policy"] ?? "";
    expect(policy, path).toMatch(/script-src 'self' 'sha256-[\w+/=]{44}';/);
    expect(res?.headers()["x-content-type-options"]).toBe("nosniff");
    await expect(page.locator("main").first()).toBeVisible();
    await page.waitForLoadState("networkidle");
    const violations = await page.evaluate(
      () => (window as unknown as { violations: string[] }).violations,
    );
    expect(violations, path).toEqual([]);
  }
  // Proof that the policy is enforced: a script that is not allowed does not run.
  const ran = await page.evaluate(() => {
    const s = document.createElement("script");
    s.textContent = "window.injected = true";
    document.body.append(s);
    return "injected" in window;
  });
  expect(ran).toBe(false);
});
