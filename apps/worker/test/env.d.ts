import type { D1Migration } from "cloudflare:test";

interface FixturePaper {
  doc: number;
  key: string;
  doi: string;
  title: string;
  abstract: string;
  nAuthors: number;
  year: number;
}

declare global {
  namespace Cloudflare {
    interface Env {
      TEST_MIGRATIONS: D1Migration[];
      /** Expected values for the fixture index (test/build-fixture-index.ts). */
      TEST_FIXTURE: Record<"paper42" | "withDoi" | "retracted", FixturePaper>;
    }
  }
}
