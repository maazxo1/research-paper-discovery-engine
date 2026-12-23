/**
 * BudgetDO (doc 03 §3, doc 06 §10): one global SQLite-backed Durable Object holding the daily
 * Workers AI neuron budget per bucket. A DO runs one request at a time, so reserve() is atomic
 * without locks. Callers reserve an estimate before calling Workers AI and reconcile with the
 * exact `neurons` the response reports.
 */
import { DurableObject } from "cloudflare:workers";

/** Daily neuron caps (doc 06 §10). They add up to the free 10,000 neurons/day. */
export const BUCKETS = {
  embed_delta: 900,
  embed_query: 400,
  rerank: 2800,
  deep: 5500,
  reserve: 400,
} as const;
export type Bucket = keyof typeof BUCKETS;

export interface Reservation {
  readonly ok: boolean;
  /** UTC day the reservation was charged to (pass it back to reconcile). */
  readonly day: string;
  readonly used: number;
  readonly cap: number;
}

const KEEP_DAYS = 14;

/** Whether a reservation request is well formed (checked by the caller, before the RPC). */
export function validReservation(bucket: string, amount: number): bucket is Bucket {
  return Object.hasOwn(BUCKETS, bucket) && Number.isFinite(amount) && amount >= 0;
}

export function utcDay(now: number): string {
  return new Date(now).toISOString().slice(0, 10);
}

export class BudgetDO extends DurableObject<Env> {
  private readonly sql: SqlStorage;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.sql.exec(`CREATE TABLE IF NOT EXISTS spend (
      day TEXT NOT NULL, bucket TEXT NOT NULL, used REAL NOT NULL,
      PRIMARY KEY (day, bucket)
    )`);
  }

  private used(day: string, bucket: Bucket): number {
    return (
      this.sql
        .exec<{ used: number }>("SELECT used FROM spend WHERE day = ? AND bucket = ?", day, bucket)
        .toArray()[0]?.used ?? 0
    );
  }

  private add(day: string, bucket: Bucket, delta: number): void {
    this.sql.exec(
      `INSERT INTO spend (day, bucket, used) VALUES (?1, ?2, max(0, ?3))
       ON CONFLICT (day, bucket) DO UPDATE SET used = max(0, used + ?3)`,
      day,
      bucket,
      delta,
    );
  }

  /** Charge `amount` neurons to today's bucket if it fits under the cap. */
  reserve(bucket: Bucket, amount: number): Reservation {
    if (!validReservation(bucket, amount)) throw new RangeError("budget: bad reservation");
    const day = utcDay(Date.now());
    const cap = BUCKETS[bucket];
    const used = this.used(day, bucket);
    if (used + amount > cap) return { ok: false, day, used, cap };
    this.add(day, bucket, amount);
    if (used === 0) {
      // First charge of the day for this bucket: drop days nobody will ask about again.
      this.sql.exec("DELETE FROM spend WHERE day < ?", utcDay(Date.now() - KEEP_DAYS * 86_400_000));
    }
    return { ok: true, day, used: used + amount, cap };
  }

  /** Replace an estimate with the exact cost (may push the bucket over its cap, never below 0). */
  reconcile(bucket: Bucket, day: string, reserved: number, actual: number): void {
    if (!Object.hasOwn(BUCKETS, bucket) || !Number.isFinite(reserved) || !Number.isFinite(actual)) {
      throw new RangeError("budget: bad reconcile");
    }
    this.add(day, bucket, actual - reserved);
  }

  /** Today's usage per bucket (for /v1/health and ops). */
  snapshot(): Record<Bucket, { used: number; cap: number }> {
    const day = utcDay(Date.now());
    const out = {} as Record<Bucket, { used: number; cap: number }>;
    for (const b of Object.keys(BUCKETS) as Bucket[]) {
      out[b] = { used: this.used(day, b), cap: BUCKETS[b] };
    }
    return out;
  }
}

export function budget(env: Env): DurableObjectStub<BudgetDO> {
  return env.BUDGET.get(env.BUDGET.idFromName("global"));
}
