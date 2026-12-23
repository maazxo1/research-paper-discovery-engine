/**
 * `GET /v1/search` parameters (doc 07 §2). Repeatable params (`field`, `subfield`) are read
 * with getAll; everything is validated before any index read.
 */
import { z } from "zod";

const int = (min: number, max: number) => z.coerce.number().int().min(min).max(max);
const bool = z.enum(["true", "false", "1", "0"]).transform((v) => v === "true" || v === "1");

export const SORTS = ["relevance", "citations", "recent", "influential_now", "seminal"] as const;
export type Sort = (typeof SORTS)[number];

const Schema = z.object({
  q: z.string().trim().min(1, "q is required").max(500, "q is at most 500 characters"),
  mode: z.enum(["quick", "standard"]).default("standard"),
  year_min: int(1900, 2100).optional(),
  year_max: int(1900, 2100).optional(),
  field: z.array(int(0, 255)).max(20).default([]),
  subfield: z.array(int(0, 65535)).max(50).default([]),
  oa: bool.optional(),
  exclude_retracted: bool.default(true),
  type: z.enum(["article", "preprint", "proceedings"]).optional(),
  min_citations: int(0, 10_000_000).optional(),
  sort: z.enum(SORTS).default("relevance"),
  page: int(1, 10).default(1),
  size: int(1, 50).default(20),
  explain: bool.default(false),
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
