import { Hono } from "hono";
import { ProblemError, problemResponse } from "./http/problem.js";

type AppEnv = { Bindings: Env; Variables: { requestId: string } };

export const app = new Hono<AppEnv>();

// Request id: honour a well-formed incoming id (for tracing), otherwise mint one.
app.use("*", async (c, next) => {
  const incoming = c.req.header("x-request-id");
  const requestId = incoming && /^[\w-]{8,64}$/.test(incoming) ? incoming : crypto.randomUUID();
  c.set("requestId", requestId);
  await next();
  c.res.headers.set("x-request-id", requestId);
});

app.get("/v1/health", async (c) => {
  const t0 = Date.now();
  const row = await c.env.DB.prepare("SELECT count(*) AS n FROM delta_papers").first<{
    n: number;
  }>();
  c.header("server-timing", `d1;dur=${Date.now() - t0}`);
  return c.json({
    status: "ok",
    environment: c.env.ENVIRONMENT,
    index_version: null, // no index deployed yet (Phase 1)
    delta_count: row?.n ?? 0,
  });
});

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
    });
  }
  // Unexpected: log with context, never leak internals to the client.
  console.error(
    JSON.stringify({ level: "error", request_id: requestId, path: c.req.path, error: String(err) }),
  );
  return problemResponse("internal", { instance: c.req.path, requestId });
});

export default app;
