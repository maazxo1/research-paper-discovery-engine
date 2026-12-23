/**
 * Search filters over the feature store (doc 04 §6, doc 06 §3.2). Query-syntax filters
 * (`year:`, `type:`) and URL parameters combine: the tighter bound wins.
 *
 * Precision notes (stated in the API docs):
 * - `min_citations` compares quantised log counts, so papers within one quantisation step
 *   below the threshold may pass.
 * - `type=proceedings` cannot be told apart from journal articles in the feature store; it is
 *   treated as "not a preprint", and the response carries a warning.
 */
import type { HotSet } from "@rpde/index-access";
import {
  FEATURE_CHUNK_DOCS,
  type FeatureChunk,
  FeatureFlag,
  quantizeLogCount,
} from "@rpde/index-format";
import type { Plan } from "@rpde/query-parser";
import type { SearchParams } from "./params.js";

export interface DocFilter {
  readonly yearMin?: number;
  readonly yearMax?: number;
  readonly fields?: ReadonlySet<number>;
  readonly subfields?: ReadonlySet<number>;
  readonly oa?: boolean;
  readonly excludeRetracted: boolean;
  /** true: preprints only; false: no preprints. */
  readonly preprint?: boolean;
  readonly minCitesLog?: number;
}

export function buildFilter(
  plan: Plan,
  p: SearchParams,
): { filter: DocFilter; warnings: string[] } {
  const warnings: string[] = [];
  const max = (a?: number, b?: number): number | undefined =>
    a === undefined ? b : b === undefined ? a : Math.max(a, b);
  const min = (a?: number, b?: number): number | undefined =>
    a === undefined ? b : b === undefined ? a : Math.min(a, b);
  const type = p.type ?? plan.filters.type;
  if (type === "proceedings") {
    warnings.push("type=proceedings is approximated as 'not a preprint'");
  }
  if (p.type !== undefined && plan.filters.type !== undefined && p.type !== plan.filters.type) {
    warnings.push("the type parameter overrides the type: clause in the query");
  }
  const yearMin = max(p.year_min, plan.filters.yearMin);
  const yearMax = min(p.year_max, plan.filters.yearMax);
  const filter: DocFilter = {
    ...(yearMin !== undefined ? { yearMin } : {}),
    ...(yearMax !== undefined ? { yearMax } : {}),
    ...(p.field.length > 0 ? { fields: new Set(p.field) } : {}),
    ...(p.subfield.length > 0 ? { subfields: new Set(p.subfield) } : {}),
    ...(p.oa !== undefined ? { oa: p.oa } : {}),
    excludeRetracted: p.exclude_retracted,
    ...(type !== undefined ? { preprint: type === "preprint" } : {}),
    ...(p.min_citations !== undefined && p.min_citations > 0
      ? { minCitesLog: quantizeLogCount(p.min_citations) }
      : {}),
  };
  if (
    filter.yearMin !== undefined &&
    filter.yearMax !== undefined &&
    filter.yearMin > filter.yearMax
  ) {
    warnings.push("the year filters exclude every year");
  }
  return { filter, warnings };
}

/** Whether record `i` of `chunk` passes the filter. Unknown years fail a year bound. */
export function passes(f: DocFilter, chunk: FeatureChunk, i: number): boolean {
  const flags = chunk.flags(i);
  if (f.excludeRetracted && flags & FeatureFlag.retracted) return false;
  if (f.oa !== undefined && Boolean(flags & FeatureFlag.openAccess) !== f.oa) return false;
  if (f.preprint !== undefined && Boolean(flags & FeatureFlag.preprint) !== f.preprint) {
    return false;
  }
  if (f.yearMin !== undefined || f.yearMax !== undefined) {
    const y = chunk.year(i);
    if (y === 0) return false;
    if (f.yearMin !== undefined && y < f.yearMin) return false;
    if (f.yearMax !== undefined && y > f.yearMax) return false;
  }
  if (f.fields !== undefined && !f.fields.has(chunk.field(i))) return false;
  if (f.subfields !== undefined && !f.subfields.has(chunk.subfield(i))) return false;
  if (f.minCitesLog !== undefined && chunk.citesLog(i) < f.minCitesLog) return false;
  return true;
}

/**
 * A doc-id predicate for the retrieval engines. Documents whose feature chunk is not loaded
 * yet cannot be checked: they pass here and are checked again after the request's chunks load
 * (or reported as `warming`).
 */
export function acceptFor(hot: HotSet, f: DocFilter): (doc: number) => boolean {
  return (doc) => {
    const chunk = hot.chunkOf(doc);
    if (chunk === null) return true;
    return passes(f, chunk, doc & (FEATURE_CHUNK_DOCS - 1));
  };
}
