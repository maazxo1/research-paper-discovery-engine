/**
 * Protects `/v1/*` from one visitor taking everything (doc 07 §7, ADR-045), and sets the
 * security headers of its responses (static files get theirs from apps/web/public/_headers).
 *
 * The per-minute allowance uses Cloudflare's rate-limit binding: it is counted near the
 * visitor, adds no round trip and is approximate, which is fine for stopping floods. What must
 * be exact (neurons, and each visitor's daily share of them) is counted in BudgetDO.
 */
import type { MiddlewareHandler } from "hono";
import { clientSubject } from "./client.js";
import { ProblemError, rateLimited } from "./problem.js";

/** The binding's window (wrangler.jsonc `ratelimits`): 300 units per 60 s and visitor. */
export const WINDOW_S = 60;

/**
 * Units a request costs. A search in the web app is three or four requests, so 300 units are
 * about 75 searches a minute: enough for a classroom behind one address. The two endpoints
 * that read the index on the Worker cost far more CPU, and are used by API clients.
 */
export function requestCost(path: string): number {
  return path === "/v1/search" || path.startsWith("/v1/papers/") ? 5 : 1;
}

/** Endpoints only our own pages use, all of which can spend neurons. */
const APP_ONLY = /^\/v1\/(search|deep)\//;

/** Who sent the request; undefined outside Cloudflare, which always sets the header. */
export function visitor(req: { header(name: string): string | undefined }): string | undefined {
  const ip = req.header("cf-connecting-ip");
  return ip === undefined || ip === "" ? undefined : clientSubject(ip);
}

export function protect(): MiddlewareHandler<{ Bindings: Env }> {
  return async (c, next) => {
    // Another site's page must not spend our budget through its visitors' browsers.
    if (APP_ONLY.test(c.req.path) && c.req.header("sec-fetch-site") === "cross-site") {
      throw new ProblemError("forbidden", "this endpoint only serves this site's own pages");
    }
    const who = visitor(c.req);
    if (who !== undefined && !(await allowed(c.env, who, requestCost(c.req.path)))) {
      throw rateLimited("too many requests in a minute", Math.floor(Date.now() / 1000) + WINDOW_S);
    }
    await next();
  };
}

/** Fails open: a broken limiter must not take the site down, and the daily budgets still hold. */
async function allowed(env: Env, key: string, delta: number): Promise<boolean> {
  try {
    return (await env.RATE_LIMIT.limit({ key, delta })).success;
  } catch (e) {
    console.warn(JSON.stringify({ level: "warn", msg: "rate limiter failed", error: String(e) }));
    return true;
  }
}

/** API responses are data: nothing in them may run, be framed, or be embedded elsewhere. */
export const API_SECURITY_HEADERS: Readonly<Record<string, string>> = {
  "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
  "x-content-type-options": "nosniff",
  "x-frame-options": "DENY",
  "referrer-policy": "strict-origin-when-cross-origin",
  "cross-origin-resource-policy": "same-origin",
  "strict-transport-security": "max-age=31536000",
};
