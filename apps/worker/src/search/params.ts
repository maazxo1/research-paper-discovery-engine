/**
 * `/v1/search` and `/v1/search/rank` parameters (doc 07 §2). Repeatable params (`field`,
 * `subfield`) are read with getAll; everything is validated before any index read.
 * zod/mini keeps the Worker bundle small (ADR-031); messages are given explicitly because
 * zod/mini loads no locale.
 */
import { SORTS } from "@rpde/search";
import * as z from "zod/mini";

const int = (name: string, min: number, max: number) =>
  z.coerce
    .number()
    .check(
      z.int(`${name} must be an integer`),
      z.minimum(min, `${name} must be at least ${min}`),
      z.maximum(max, `${name} must be at most ${max}`),
    );
const bool = (name: string) =>
  z.pipe(
    z.enum(["true", "false", "1", "0"], `${name} must be true or false`),
    z.transform((v) => v === "true" || v === "1"),
  );
const oneOf = <T extends readonly [string, ...string[]]>(name: string, values: T) =>
  z.enum(values, `${name} must be one of ${values.join(", ")}`);

export type { Sort } from "@rpde/search";

const Schema = z.object({
  q: z
    .string()
    .check(
      z.trim(),
      z.minLength(1, "q is required"),
      z.maxLength(500, "q is at most 500 characters"),
    ),
  mode: z._default(oneOf("mode", ["quick", "standard"]), "standard"),
  year_min: z.optional(int("year_min", 1900, 2100)),
  year_max: z.optional(int("year_max", 1900, 2100)),
  field: z._default(
    z.array(int("field", 0, 255)).check(z.maxLength(20, "at most 20 field values")),
    [],
  ),
  subfield: z._default(
    z.array(int("subfield", 0, 65535)).check(z.maxLength(50, "at most 50 subfield values")),
    [],
  ),
  oa: z.optional(bool("oa")),
  exclude_retracted: z._default(bool("exclude_retracted"), true),
  type: z.optional(oneOf("type", ["article", "preprint", "proceedings"])),
  min_citations: z.optional(int("min_citations", 0, 10_000_000)),
  sort: z._default(oneOf("sort", SORTS), "relevance"),
  page: z._default(int("page", 1, 10), 1),
  size: z._default(int("size", 1, 50), 20),
  explain: z._default(bool("explain"), false),
});
export type SearchParams = z.infer<typeof Schema>;

export type ParseResult =
  | { readonly ok: true; readonly params: SearchParams }
  | { readonly ok: false; readonly detail: string };

export function parseSearchParams(url: URL): ParseResult {
  const sp = url.searchParams;
  const one = (k: string): string | undefined => sp.get(k) ?? undefined;
  const raw = {
    q: one("q") ?? "",
    mode: one("mode"),
    year_min: one("year_min"),
    year_max: one("year_max"),
    field: sp.getAll("field"),
    subfield: sp.getAll("subfield"),
    oa: one("oa"),
    exclude_retracted: one("exclude_retracted"),
    type: one("type"),
    min_citations: one("min_citations"),
    sort: one("sort"),
    page: one("page"),
    size: one("size"),
    explain: one("explain"),
  };
  const r = Schema.safeParse(raw);
  if (!r.success) {
    const i = r.error.issues[0];
    return { ok: false, detail: `${i?.path.join(".") || "query"}: ${i?.message ?? "invalid"}` };
  }
  if (
    r.data.year_min !== undefined &&
    r.data.year_max !== undefined &&
    r.data.year_min > r.data.year_max
  ) {
    return { ok: false, detail: "year_min must not exceed year_max" };
  }
  return { ok: true, params: r.data };
}
