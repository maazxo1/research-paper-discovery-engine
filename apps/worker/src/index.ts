import { Hono } from "hono";
import { deepRoutes } from "./deep/routes.js";
import { workersAiEmbedder } from "./embed.js";
import { ProblemError, problemResponse } from "./http/problem.js";
import { API_SECURITY_HEADERS, protect } from "./http/protect.js";
import { preloadIndex, tryGetIndex } from "./index-state.js";
import { scheduled } from "./ingest/scheduled.js";
import { getPaper } from "./routes/papers.js";
import { getStatus } from "./routes/status.js";
import { embedRoute } from "./search/embed-route.js";
import { rankRoute } from "./search/rank-route.js";
import { rerankRoute } from "./search/rerank-route.js";
import { type SearchDeps, searchRoute } from "./search/route.js";
import { warmUp } from "./search/warm-up.js";

export { BudgetDO } from "./budget.js";

type AppEnv = { Bindings: Env; Variables: { requestId: string } };

/**
 * Requests this isolate has served. The first one also pays module start-up and the
 * per-isolate index state, so it is logged: `wrangler tail` then tells fresh-isolate CPU
 * apart from warm (doc 08: cold vs warm isolates).
 */
let served = 0;
/** True while the start-up searches run; they are not requests. */
let starting = true;
/** Start-up searches completed (ADR-053): 0 if they failed, or no index is packed in. */
let warmed = 0;

/** Production wiring; tests pass their own dependencies (e.g. a deterministic embedder). */
export const PROD_DEPS: SearchDeps = { embedder: workersAiEmbedder };

export function createApp(deps: SearchDeps = PROD_DEPS): Hono<AppEnv> {
  const app = new Hono<AppEnv>();

  // Request id: honour a well-formed incoming id (for tracing), otherwise mint one.
  app.use("*", async (c, next) => {
    const incoming = c.req.header("x-request-id");
    const requestId = incoming && /^[\w-]{8,64}$/.test(incoming) ? incoming : crypto.randomUUID();
    c.set("requestId", requestId);
    if (!starting && served++ === 0) {
      console.log(JSON.stringify({ msg: "isolate_start", request_id: requestId }));
    }
    await next();
    c.res.headers.set("x-request-id", requestId);
    for (const [name, value] of Object.entries(API_SECURITY_HEADERS)) {
      c.res.headers.set(name, value);
    }
  });
  app.use("/v1/*", protect());

  app.get("/v1/health", async (c) => {
    const t0 = Date.now();
    const [row, idx] = await Promise.all([
      // Two rows (ADR-022): count(*) over delta_papers would read every row on every probe.
      c.env.DB.prepare(
        `SELECT v AS n, (SELECT watermark FROM ingest_state WHERE source = 'arxiv') AS collected_to
         FROM delta_stats WHERE k = 'n_papers'`,
      )
        .first<{ n: number; collected_to: string | null }>()
        // Search works without D1 (keyword search, no new papers), so this is not an outage.
        .catch(() => "down" as const),
      tryGetIndex(c.env),
    ]);
    c.header("server-timing", `d1;dur=${Date.now() - t0}`);
    if (idx !== null) c.header("x-index-version", String(idx.handle.v));
    const papers = row === "down" ? null : row;
    return c.json({
      status: row === "down" ? "degraded" : "ok",
      environment: c.env.ENVIRONMENT,
      index_version: idx?.handle.v ?? null,
      index_docs: idx?.handle.manifest.corpus.n_docs ?? null,
      start_up_searches: warmed,
      delta_count: row === "down" ? null : (papers?.n ?? 0),
      // Every arXiv paper submitted before this has been collected (the daily check watches it).
      delta_collected_to: papers?.collected_to ?? null,
    });
  });

  app.get("/v1/admin/status", getStatus);
  app.get("/v1/papers/*", getPaper);
  app.get("/v1/search", searchRoute(deps));
  // The web app's search: retrieval runs in the browser (ADR-031).
  app.get("/v1/search/embed", embedRoute(deps));
  app.post("/v1/search/rank", rankRoute());
  app.post("/v1/search/rerank", rerankRoute());
  deepRoutes(app);

  app.notFound((c) =>
    problemResponse("not-found", { instance: c.req.path, requestId: c.get("requestId") }),
  );

  app.onError((err, c) => {
    const requestId = c.get("requestId") ?? crypto.randomUUID();
    if (err instanceof ProblemError) {
      return problemResponse(err.type, {
        detail: err.detail,
        instance: c.req.path,
        requestId,
        extra: err.extra,
        headers: err.headers,
      });
    }
    // Unexpected: log with context, never leak internals to the client.
    console.error(
      JSON.stringify({
        level: "error",
        request_id: requestId,
        path: c.req.path,
        error: String(err),
      }),
    );
    return problemResponse("internal", { instance: c.req.path, requestId });
  });

  return app;
}

export const app = createApp();

try {
  const idx = await preloadIndex();
  if (idx !== null) {
    const { v, manifest } = idx.handle;
    warmed = await warmUp({ fetch: app.fetch, indexVersion: v, nDocs: manifest.corpus.n_docs });
  }
} catch (e) {
  // Only optimisations: without them the first searches of an isolate cost more CPU.
  console.warn(JSON.stringify({ level: "warn", msg: "start-up work failed", error: String(e) }));
}
starting = false;

export default { fetch: app.fetch, scheduled } satisfies ExportedHandler<Env>;
