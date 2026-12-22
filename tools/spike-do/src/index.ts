/**
 * Phase-0 spike 07: the DeepSearchDO pattern on Workers Free.
 * A run is an alarm-driven state machine (one short invocation per step), state in DO SQLite,
 * progress pushed to clients over hibernatable WebSockets (ctx.acceptWebSocket).
 *   GET /run/{id}/ws            WebSocket; receives {step, at} per alarm, then {done}
 *   POST /run/{id}/start?steps=N&gapMs=M
 *   GET /run/{id}/status        steps log with scheduled vs actual alarm times
 */
import { DurableObject } from "cloudflare:workers";

interface Env {
  RUNS: DurableObjectNamespace<RunDO>;
}

export class RunDO extends DurableObject<Env> {
  private readonly sql: SqlStorage;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.sql.exec(`CREATE TABLE IF NOT EXISTS run (k TEXT PRIMARY KEY, v INTEGER NOT NULL)`);
    this.sql.exec(`CREATE TABLE IF NOT EXISTS steps (
      step INTEGER PRIMARY KEY, scheduled_at INTEGER NOT NULL, fired_at INTEGER NOT NULL,
      sockets INTEGER NOT NULL, constructed_at INTEGER NOT NULL)`);
    // Constructor time tells us whether the object was evicted/hibernated between steps.
    this.constructedAt = Date.now();
  }
  private readonly constructedAt: number;

  private get(k: string): number | undefined {
    return this.sql.exec<{ v: number }>("SELECT v FROM run WHERE k = ?", k).toArray()[0]?.v;
  }
  private set(k: string, v: number): void {
    this.sql.exec(
      "INSERT INTO run (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
      k,
      v,
    );
  }

  override async fetch(req: Request): Promise<Response> {
    const url = new URL(req.url);
    if (url.pathname.endsWith("/ws")) {
      if (req.headers.get("upgrade") !== "websocket")
        return new Response("expected websocket", { status: 426 });
      const pair = new WebSocketPair();
      this.ctx.acceptWebSocket(pair[1]); // hibernatable: the DO may be evicted while sockets stay open
      return new Response(null, { status: 101, webSocket: pair[0] });
    }
    if (url.pathname.endsWith("/start")) {
      const steps = Number(url.searchParams.get("steps") ?? 5);
      const gapMs = Number(url.searchParams.get("gapMs") ?? 2000);
      this.sql.exec("DELETE FROM steps");
      this.set("steps", steps);
      this.set("gap", gapMs);
      this.set("next", 1);
      const at = Date.now() + gapMs;
      this.set("scheduled", at);
      await this.ctx.storage.setAlarm(at);
      return Response.json({ started: true, steps, gapMs });
    }
    if (url.pathname.endsWith("/status")) {
      return Response.json({
        steps: this.sql.exec("SELECT * FROM steps ORDER BY step").toArray(),
        sockets: this.ctx.getWebSockets().length,
      });
    }
    return new Response("not found", { status: 404 });
  }

  override async alarm(): Promise<void> {
    const step = this.get("next") ?? 1;
    const total = this.get("steps") ?? 0;
    const firedAt = Date.now();
    const sockets = this.ctx.getWebSockets();
    this.sql.exec(
      "INSERT OR REPLACE INTO steps VALUES (?, ?, ?, ?, ?)",
      step,
      this.get("scheduled") ?? 0,
      firedAt,
      sockets.length,
      this.constructedAt,
    );
    const msg = JSON.stringify(step >= total ? { done: true, step } : { step, at: firedAt });
    for (const ws of sockets) ws.send(msg);
    if (step < total) {
      const at = Date.now() + (this.get("gap") ?? 2000);
      this.set("next", step + 1);
      this.set("scheduled", at);
      await this.ctx.storage.setAlarm(at);
    }
  }

  override async webSocketMessage(ws: WebSocket, message: string | ArrayBuffer): Promise<void> {
    // Proves the object is re-created on demand after hibernation and can still answer.
    ws.send(JSON.stringify({ echo: String(message), constructedAt: this.constructedAt }));
  }

  override async webSocketClose(ws: WebSocket, code: number): Promise<void> {
    ws.close(code, "bye");
  }
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const m = new URL(req.url).pathname.match(/^\/run\/([\w-]{1,64})\//);
    if (!m?.[1]) return new Response("use /run/{id}/(ws|start|status)", { status: 404 });
    return env.RUNS.get(env.RUNS.idFromName(m[1])).fetch(req);
  },
} satisfies ExportedHandler<Env>;
