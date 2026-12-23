/**
 * RFC 9457 problem details: the single place where errors become HTTP responses.
 * Spec: docs/07-api-spec.md §1.
 */
export type ProblemType =
  | "validation-error"
  | "unauthenticated"
  | "forbidden"
  | "not-found"
  | "rate-limited"
  | "budget-exhausted"
  | "upstream-unavailable"
  | "index-unavailable"
  | "index-version-mismatch"
  | "rerank-token-used"
  | "internal";

const STATUS: Record<ProblemType, number> = {
  "validation-error": 400,
  unauthenticated: 401,
  forbidden: 403,
  "not-found": 404,
  "rate-limited": 429,
  "budget-exhausted": 429,
  "upstream-unavailable": 503,
  "index-unavailable": 503,
  "index-version-mismatch": 409,
  "rerank-token-used": 409,
  internal: 500,
};

const TITLE: Record<ProblemType, string> = {
  "validation-error": "Invalid request",
  unauthenticated: "Authentication required",
  forbidden: "Forbidden",
  "not-found": "Not found",
  "rate-limited": "Too many requests",
  "budget-exhausted": "Daily AI budget exhausted",
  "upstream-unavailable": "Upstream service unavailable",
  "index-unavailable": "Search index unavailable",
  "index-version-mismatch": "Index version changed",
  "rerank-token-used": "Rerank token expired or already used",
  internal: "Internal error",
};

/** Expected, client-visible failure. Throw it (or return its response) from handlers. */
export class ProblemError extends Error {
  constructor(
    readonly type: ProblemType,
    readonly detail?: string,
    readonly extra: Record<string, unknown> = {},
  ) {
    super(detail ?? TITLE[type]);
    this.name = "ProblemError";
  }
}

export function problemResponse(
  type: ProblemType,
  opts: {
    detail?: string | undefined;
    instance: string;
    requestId: string;
    extra?: Record<string, unknown>;
  },
): Response {
  const body = {
    type: `https://rpde.dev/problems/${type}`,
    title: TITLE[type],
    status: STATUS[type],
    ...(opts.detail === undefined ? {} : { detail: opts.detail }),
    instance: opts.instance,
    request_id: opts.requestId,
    ...opts.extra,
  };
  return new Response(JSON.stringify(body), {
    status: STATUS[type],
    headers: { "content-type": "application/problem+json", "x-request-id": opts.requestId },
  });
}
