/**
 * Query embeddings (doc 06 §3.2, §10; ADR-028).
 *
 * Order of lookups: isolate LRU → D1 cache (2-day TTL) → Workers AI. A Workers AI call first
 * reserves neurons from BudgetDO's `embed_query` bucket and reconciles with the exact cost the
 * response reports. Every failure (budget, timeout, model error) is a value, not an exception:
 * the search answers lexically with `degraded: ["dense"]`.
 */
import { decodeF16Array, encodeF16Array } from "@rpde/codecs";
import { reportedNeurons, withTimeout } from "./ai/call.js";
import { logModelFailure } from "./ai/models.js";
import { budget, type Reservation } from "./budget.js";
import { EMBED_DIM, EMBED_MODEL, QUERY_INSTRUCTION, queryReserve } from "./embedder.js";

export { EMBED_DIM, EMBED_MODEL, QUERY_INSTRUCTION } from "./embedder.js";
export const EMBED_TIMEOUT_MS = 1500;
const CACHE_TTL_S = 2 * 86_400;
const LRU_SIZE = 512;
/** Prune expired D1 rows on roughly one cache write in this many. */
const PRUNE_EVERY = 50;

export type EmbedResult =
  | {
      readonly ok: true;
      readonly vector: Float32Array;
      readonly source: "memory" | "d1" | "ai";
      readonly neurons: number;
    }
  | { readonly ok: false; readonly reason: "budget" | "timeout" | "error" };

/** New query embeddings one visitor may cause a day; repeated queries come from the caches. */
export const EMBEDS_PER_DAY = 2000;

export interface Embedder {
  /** `visitor` (`http/protect.ts`) is counted against the daily share; without one, nobody is. */
  embed(
    text: string,
    ctx: Pick<ExecutionContext, "waitUntil">,
    visitor?: string,
  ): Promise<EmbedResult>;
}

/** What the embedding is computed on, and cached under: NFC, single spaces, trimmed. */
export function normalizeQueryText(text: string): string {
  return text.normalize("NFC").replace(/\s+/gu, " ").trim();
}

async function cacheKey(text: string): Promise<string> {
  const digest = await crypto.subtle.digest(
    "SHA-256",
    // The model and instruction are part of the key: changing either must miss the cache.
    new TextEncoder().encode(`${EMBED_MODEL}\n${QUERY_INSTRUCTION}\n${text}`),
  );
  return [...new Uint8Array(digest).subarray(0, 16)]
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

/** Least-recently-used map (Map keeps insertion order; a hit re-inserts). */
class Lru<V> {
  private readonly m = new Map<string, V>();
  constructor(private readonly max: number) {}
  get(k: string): V | undefined {
    const v = this.m.get(k);
    if (v !== undefined) {
      this.m.delete(k);
      this.m.set(k, v);
    }
    return v;
  }
  set(k: string, v: V): void {
    this.m.delete(k);
    this.m.set(k, v);
    if (this.m.size > this.max) this.m.delete(this.m.keys().next().value as string);
  }
  clear(): void {
    this.m.clear();
  }
}

const memory = new Lru<Float32Array>(LRU_SIZE);
let writes = 0;

function toVector(out: unknown): Float32Array | null {
  const data = (out as { data?: unknown } | null)?.data;
  const row = Array.isArray(data) ? data[0] : undefined;
  if (!Array.isArray(row) || row.length !== EMBED_DIM) return null;
  const v = Float32Array.from(row as number[]);
  return v.every(Number.isFinite) ? v : null;
}

export function workersAiEmbedder(env: Env): Embedder {
  return {
    async embed(raw, ctx, visitor) {
      const text = normalizeQueryText(raw);
      const key = await cacheKey(text);
      const hit = memory.get(key);
      if (hit !== undefined) return { ok: true, vector: hit, source: "memory", neurons: 0 };

      const now = Math.floor(Date.now() / 1000);
      try {
        const row = await env.DB.prepare(
          "SELECT vec FROM query_embed_cache WHERE key = ? AND created > ?",
        )
          .bind(key, now - CACHE_TTL_S)
          .first<{ vec: ArrayBuffer | number[] }>();
        const bytes = row === null ? null : blobBytes(row.vec);
        if (bytes !== null && bytes.byteLength === EMBED_DIM * 2) {
          const v = decodeF16Array(new Uint16Array(bytes.buffer, bytes.byteOffset, EMBED_DIM));
          memory.set(key, v);
          return { ok: true, vector: v, source: "d1", neurons: 0 };
        }
      } catch (e) {
        // A cache failure must not cost the search its dense list; fall through to the model.
        console.warn(
          JSON.stringify({ level: "warn", msg: "embed cache read failed", error: String(e) }),
        );
      }

      const stub = budget(env);
      const reserve = queryReserve(text);
      let r: Reservation | null;
      try {
        r = await stub.admitEmbed({
          neurons: reserve,
          ...(visitor === undefined
            ? {}
            : { visitor: { subject: `embed:${visitor}`, perDay: EMBEDS_PER_DAY } }),
        });
      } catch (e) {
        // Without the budget there is no permission to spend: answer by keywords.
        console.error(
          JSON.stringify({ level: "error", msg: "embed budget failed", error: String(e) }),
        );
        return { ok: false, reason: "error" };
      }
      if (r === null) return { ok: false, reason: "budget" };

      let out: unknown;
      try {
        out = await withTimeout(
          env.AI.run(EMBED_MODEL, { queries: [text], instruction: QUERY_INSTRUCTION }),
          EMBED_TIMEOUT_MS,
        );
      } catch (e) {
        logModelFailure(EMBED_MODEL, e);
        out = null;
      }
      if (out === "timeout") {
        // The call may still complete and be billed: keep the reservation as the estimate.
        return { ok: false, reason: "timeout" };
      }
      const vector = toVector(out);
      const neurons = reportedNeurons(out) ?? (vector === null ? 0 : reserve);
      ctx.waitUntil(stub.reconcile(r.bucket, r.day, reserve, neurons));
      if (vector === null) return { ok: false, reason: "error" };

      memory.set(key, vector);
      ctx.waitUntil(storeInD1(env, key, vector, now));
      return { ok: true, vector, source: "ai", neurons };
    },
  };
}

/** D1 returns BLOB columns as an ArrayBuffer or, in some runtimes, as an array of bytes. */
function blobBytes(v: ArrayBuffer | number[] | null | undefined): Uint8Array | null {
  if (v instanceof ArrayBuffer) return new Uint8Array(v.slice(0));
  if (Array.isArray(v)) return Uint8Array.from(v);
  return null;
}

async function storeInD1(env: Env, key: string, v: Float32Array, now: number): Promise<void> {
  try {
    const h = encodeF16Array(v);
    const stmts = [
      env.DB.prepare(
        "INSERT OR REPLACE INTO query_embed_cache (key, vec, created) VALUES (?, ?, ?)",
      ).bind(key, new Uint8Array(h.buffer, h.byteOffset, h.byteLength), now),
    ];
    if (++writes % PRUNE_EVERY === 0) {
      stmts.push(
        env.DB.prepare("DELETE FROM query_embed_cache WHERE created <= ?").bind(now - CACHE_TTL_S),
      );
    }
    await env.DB.batch(stmts);
  } catch (e) {
    console.warn(
      JSON.stringify({ level: "warn", msg: "embed cache write failed", error: String(e) }),
    );
  }
}

/** Empties the isolate cache: for tests, and after the start-up searches. */
export function clearEmbedMemory(): void {
  memory.clear();
}
