import { execFileSync } from "node:child_process";
import { cpSync, existsSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";

/**
 * Site = the built SPA (apps/worker/public) + the fixture index. Run by the Playwright
 * webServer command before `wrangler dev` starts (webServer starts before globalSetup).
 */
function prepareSite(): void {
  const here = import.meta.dirname;
  const site = join(here, ".site");
  const built = join(here, "../../worker/public");
  if (!existsSync(join(built, "index.html"))) {
    throw new Error("build the web app first: pnpm --filter @rpde/web build");
  }
  rmSync(site, { recursive: true, force: true });
  for (const p of ["index.html", "app", "favicon.svg", "_headers"])
    cpSync(join(built, p), join(site, p), { recursive: true });
  const require = createRequire(join(here, "../../worker/package.json"));
  execFileSync(
    process.execPath,
    [
      require.resolve("tsx/cli"),
      "test/build-fixture-index.ts",
      join(site),
      join(here, ".fixture-expect.json"),
      "--foreign-model",
    ],
    { cwd: join(here, "../../worker"), stdio: "inherit" },
  );
}

prepareSite();
