// Removes the previous SPA build from apps/worker/public, leaving the index (idx/) alone.
import { rmSync } from "node:fs";
import { join } from "node:path";

const pub = join(import.meta.dirname, "../../worker/public");
for (const p of ["app", "index.html", "favicon.svg", "_headers"])
  rmSync(join(pub, p), { recursive: true, force: true });
