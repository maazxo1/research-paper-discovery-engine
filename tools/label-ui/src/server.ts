/**
 * `pnpm --filter @rpde/label-ui start -- <audit.jsonl> <human-labels.jsonl> [port]`
 *
 * Serves the labelling page on 127.0.0.1 only (never on the network). The page asks for
 * the pair at a position and posts grades; everything else is in the store.
 */

import { readFileSync } from "node:fs";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { pathToFileURL } from "node:url";
import { AuditStore } from "./store.js";

const PAGE = readFileSync(new URL("./page.html", import.meta.url), "utf8");
const MAX_BODY = 4096;

function send(res: ServerResponse, status: number, body: unknown): void {
  const text = typeof body === "string" ? body : JSON.stringify(body);
  res.writeHead(status, {
    "content-type": typeof body === "string" ? "text/html; charset=utf-8" : "application/json",
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
  });
  res.end(text);
}

async function body(req: IncomingMessage): Promise<unknown> {
  let n = 0;
  const chunks: Buffer[] = [];
  for await (const c of req) {
    n += (c as Buffer).length;
    if (n > MAX_BODY) throw new RangeError("body too large");
    chunks.push(c as Buffer);
  }
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

export function app(store: AuditStore): Server {
  return createServer(async (req, res) => {
    const url = new URL(req.url ?? "/", "http://localhost");
    try {
      if (req.method === "GET" && url.pathname === "/") return send(res, 200, PAGE);
      if (req.method === "GET" && url.pathname === "/api/pair") {
        const raw = url.searchParams.get("at");
        const at = raw === null ? store.firstOpen() : Number(raw);
        if (!Number.isInteger(at) || at < 0 || at > store.pairs.length) {
          return send(res, 400, { error: "bad position" });
        }
        const pair = store.pairs[at] ?? null;
        return send(res, 200, {
          at,
          total: store.pairs.length,
          done: store.done,
          pair,
          grade: pair === null ? null : store.grade(pair.id),
        });
      }
      if (req.method === "POST" && url.pathname === "/api/label") {
        // Same-origin only: a page elsewhere must not be able to post labels.
        if (
          req.headers.origin !== undefined &&
          req.headers.origin !== `http://${req.headers.host}`
        ) {
          return send(res, 403, { error: "cross-origin" });
        }
        const b = (await body(req)) as { id?: unknown; grade?: unknown };
        if (typeof b.id !== "string") return send(res, 400, { error: "id" });
        const l = store.label(b.id, b.grade);
        return send(res, 200, { ok: true, label: l, done: store.done });
      }
      return send(res, 404, { error: "not found" });
    } catch (e) {
      if (e instanceof RangeError || e instanceof SyntaxError) {
        return send(res, 400, { error: "bad request" });
      }
      console.error(e);
      return send(res, 500, { error: "internal error" });
    }
  });
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const [pairs, labels, port = "8810"] = process.argv.slice(2).filter((a) => a !== "--");
  if (pairs === undefined || labels === undefined) {
    console.error("usage: start -- <audit.jsonl> <human-labels.jsonl> [port]");
    process.exit(2);
  }
  const store = new AuditStore(pairs, labels);
  app(store).listen(Number(port), "127.0.0.1", () => {
    console.log(
      `labelling ${store.pairs.length} pairs (${store.done} done) at http://127.0.0.1:${port}/`,
    );
  });
}
