/**
 * What every search endpoint does first (doc 07 §2): validate the parameters, open the index,
 * parse the query and build the filter. Plus the `server-timing` helper and structured logs.
 */
import { IndexUnavailableError } from "@rpde/index-access";
import {
  dropsWords,
  MAX_LEX_TERMS,
  plan as makePlan,
  type Plan,
  termCapWarning,
} from "@rpde/query-parser";
import type { Context } from "hono";
import { ProblemError } from "../http/problem.js";
import { getIndex, type IndexState } from "../index-state.js";
import { buildFilter, type DocFilter } from "./filters.js";
import { parseSearchParams, type SearchParams } from "./params.js";

export type Ctx = Context<{ Bindings: Env; Variables: { requestId: string } }>;

export class Timer {
  private readonly t0 = performance.now();
  private readonly parts: string[] = [];
  mark<T>(name: string, p: Promise<T>): Promise<T> {
    const start = performance.now();
    return p.finally(() =>
      this.parts.push(`${name};dur=${(performance.now() - start).toFixed(1)}`),
    );
  }
  header(): string {
    return [...this.parts, `total;dur=${(performance.now() - this.t0).toFixed(1)}`].join(", ");
  }
}

export function log(level: "warn" | "error", msg: string, requestId: string, e: unknown): void {
  console[level](JSON.stringify({ level, msg, request_id: requestId, error: String(e) }));
}

export async function openIndexOr503(env: Env): Promise<IndexState> {
  try {
    return await getIndex(env);
  } catch (e) {
    if (e instanceof IndexUnavailableError) throw new ProblemError("index-unavailable", e.message);
    throw e;
  }
}

export interface Prepared {
  readonly params: SearchParams;
  readonly plan: Plan;
  readonly filter: DocFilter;
  readonly warnings: string[];
}

/**
 * Validates the query string and parses the query. Throws a 400 problem when invalid.
 * `maxTerms` is the lexical term cap of the route's retrieval budget; the warning about
 * dropped terms names that cap, not the parser's.
 */
export function prepareSearch(url: URL, maxTerms: number): Prepared {
  const parsed = parseSearchParams(url);
  if (!parsed.ok) throw new ProblemError("validation-error", parsed.detail);
  const params = parsed.params;
  const plan = makePlan(params.q);
  const { filter, warnings } = buildFilter(plan, params);
  const capped = termCapWarning(MAX_LEX_TERMS);
  warnings.push(...plan.warnings.filter((w) => w !== capped));
  if (plan.warnings.includes(capped) || dropsWords(plan.lexTerms, maxTerms)) {
    warnings.push(termCapWarning(Math.min(maxTerms, MAX_LEX_TERMS)));
  }
  if (plan.cites.length > 0 || plan.citedBy.length > 0) {
    warnings.push("cites: and citedby: are only supported in Deep Search");
  }
  return { params, plan, filter, warnings };
}
