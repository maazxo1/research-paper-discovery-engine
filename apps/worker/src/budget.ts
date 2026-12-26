/**
 * BudgetDO (doc 03 §3, doc 06 §10): one global SQLite-backed Durable Object holding the daily
 * Workers AI neuron budget per bucket, the single-use rerank-token nonces and fixed-window
 * rate counters, and the Deep Search runs in progress. A DO runs one request at a time, so every method is atomic without locks.
 * Callers reserve an estimate before calling Workers AI and reconcile with the exact
 * `neurons` the response reports. Expired nonces and counters are purged by an alarm.
 *
 * Every method takes an optional `nowMs`, defaulting to the clock, so a whole day can be
 * replayed in a test (test/budget-sim.test.ts). Only this Worker can reach the DO.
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

/** From this UTC hour, `rerank` may borrow what is left of `reserve` (doc 06 §10). */
export const BORROW_AFTER_UTC_HOUR = 18;

/**
 * Degradation order (doc 06 §10): when `embed_query` is spent, a query embedding may be
 * charged to today's unspent `rerank` instead. Dense retrieval is worth more than a rerank
 * (rows B vs G), so under load the rerank is what goes first; `embed_delta` (new papers)
 * neither lends nor borrows.
 */
export const LENDS_TO_EMBED_QUERY: Bucket = "rerank";

/** How often one Deep Search run may take each step (doc 16 §4). */
export const DEEP_STEP_LIMITS = { plan: 2, grade: 12, explain: 1 } as const;
export type DeepStep = keyof typeof DEEP_STEP_LIMITS;

export interface Reservation {
  readonly ok: boolean;
  /** UTC day the reservation was charged to (pass it back to reconcile). */
  readonly day: string;
  /** The bucket actually charged: `reserve` when `rerank` borrowed (pass it to reconcile). */
  readonly bucket: Bucket;
  readonly used: number;
  readonly cap: number;
}

export interface RateResult {
  readonly ok: boolean;
  readonly count: number;
  /** When the current window ends, Unix seconds. */
  readonly resetS: number;
}

const KEEP_DAYS = 14;
const DAY_MS = 86_400_000;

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
    this.sql.exec(`CREATE TABLE IF NOT EXISTS nonces (
      n TEXT PRIMARY KEY, exp INTEGER NOT NULL
    )`);
    this.sql.exec(`CREATE TABLE IF NOT EXISTS rates (
      subject TEXT NOT NULL, until INTEGER NOT NULL, n INTEGER NOT NULL,
      PRIMARY KEY (subject, until)
    )`);
    this.sql.exec(`CREATE TABLE IF NOT EXISTS runs (
      id TEXT PRIMARY KEY, exp INTEGER NOT NULL, day TEXT NOT NULL,
      reserved REAL NOT NULL, spent REAL NOT NULL DEFAULT 0,
      plan INTEGER NOT NULL DEFAULT 0, grade INTEGER NOT NULL DEFAULT 0,
      explain INTEGER NOT NULL DEFAULT 0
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

  /**
   * Charge `amount` neurons to today's bucket if it fits under the cap. If it does not fit,
   * an `embed_query` reservation may be charged to `rerank`, and after 18:00 UTC a `rerank`
   * reservation to `reserve`. The returned `bucket` is the one charged.
   */
  reserve(bucket: Bucket, amount: number, nowMs: number = Date.now()): Reservation {
    if (!validReservation(bucket, amount)) throw new RangeError("budget: bad reservation");
    const day = utcDay(nowMs);
    const used = this.used(day, bucket);
    if (used === 0) {
      // First charge of the day for this bucket: drop days nobody will ask about again.
      this.sql.exec("DELETE FROM spend WHERE day < ?", utcDay(nowMs - KEEP_DAYS * DAY_MS));
    }
    if (used + amount <= BUCKETS[bucket]) {
      this.add(day, bucket, amount);
      return { ok: true, day, bucket, used: used + amount, cap: BUCKETS[bucket] };
    }
    const lender =
      bucket === "embed_query"
        ? LENDS_TO_EMBED_QUERY
        : bucket === "rerank" && new Date(nowMs).getUTCHours() >= BORROW_AFTER_UTC_HOUR
          ? "reserve"
          : null;
    if (lender !== null) {
      const lent = this.used(day, lender);
      if (lent + amount <= BUCKETS[lender]) {
        this.add(day, lender, amount);
        return { ok: true, day, bucket: lender, used: lent + amount, cap: BUCKETS[lender] };
      }
    }
    return { ok: false, day, bucket, used, cap: BUCKETS[bucket] };
  }

  /** Replace an estimate with the exact cost (may push the bucket over its cap, never below 0). */
  reconcile(bucket: Bucket, day: string, reserved: number, actual: number): void {
    if (!Object.hasOwn(BUCKETS, bucket) || !Number.isFinite(reserved) || !Number.isFinite(actual)) {
      throw new RangeError("budget: bad reconcile");
    }
    this.add(day, bucket, actual - reserved);
  }

  /** Today's usage per bucket (for /v1/health, ops and query performance prediction). */
  snapshot(nowMs: number = Date.now()): Record<Bucket, { used: number; cap: number }> {
    const day = utcDay(nowMs);
    const out = {} as Record<Bucket, { used: number; cap: number }>;
    for (const b of Object.keys(BUCKETS) as Bucket[]) {
      out[b] = { used: this.used(day, b), cap: BUCKETS[b] };
    }
    return out;
  }

  /**
   * Claim a single-use nonce until `expS` (Unix seconds). False if it was already claimed
   * or has expired: a rerank token reranks once.
   */
  async claim(nonce: string, expS: number, nowMs: number = Date.now()): Promise<boolean> {
    if (nonce.length === 0 || nonce.length > 64 || !Number.isInteger(expS)) {
      throw new RangeError("budget: bad nonce");
    }
    if (expS * 1000 < nowMs) return false;
    // Check, then insert: one request at a time, so this is atomic. (`rowsWritten` would also
    // count the primary-key index, so it cannot tell a new row from an ignored one.)
    const seen = this.sql.exec("SELECT 1 FROM nonces WHERE n = ?", nonce).toArray().length > 0;
    if (seen) return false;
    this.sql.exec("INSERT INTO nonces (n, exp) VALUES (?, ?)", nonce, expS);
    await this.purgeAt(expS * 1000 + 1000);
    return true;
  }

  /** Fixed-window counter: at most `limit` events per `windowS` seconds for `subject`. */
  async rate(
    subject: string,
    windowS: number,
    limit: number,
    nowMs: number = Date.now(),
  ): Promise<RateResult> {
    if (subject.length === 0 || subject.length > 128 || !(windowS >= 1) || !(limit >= 0)) {
      throw new RangeError("budget: bad rate");
    }
    const nowS = Math.floor(nowMs / 1000);
    const until = (Math.floor(nowS / windowS) + 1) * windowS;
    // Over the limit: answer without a write, so a flood cannot use up the free daily writes.
    const seen = this.sql
      .exec<{ n: number }>("SELECT n FROM rates WHERE subject = ? AND until = ?", subject, until)
      .toArray()[0]?.n;
    if (seen !== undefined && seen >= limit) return { ok: false, count: seen + 1, resetS: until };
    const row = this.sql
      .exec<{ n: number }>(
        `INSERT INTO rates (subject, until, n) VALUES (?1, ?2, 1)
         ON CONFLICT (subject, until) DO UPDATE SET n = n + 1
         RETURNING n`,
        subject,
        until,
      )
      .one();
    if (row.n === 1) await this.purgeAt(until * 1000 + 1000);
    return { ok: row.n <= limit, count: row.n, resetS: until };
  }

  /**
   * Neurons for one query embedding, after the visitor's daily share (ADR-045). Null when
   * either is used up: the search then answers by keywords.
   */
  async admitEmbed(
    a: {
      readonly neurons: number;
      readonly visitor?: { readonly subject: string; readonly perDay: number };
    },
    nowMs: number = Date.now(),
  ): Promise<Reservation | null> {
    if (a.visitor !== undefined) {
      const r = await this.rate(a.visitor.subject, 86_400, a.visitor.perDay, nowMs);
      if (!r.ok) return null;
    }
    const reservation = this.reserve("embed_query", a.neurons, nowMs);
    return reservation.ok ? reservation : null;
  }

  /**
   * Everything a rerank call needs, in one round trip: the visitor's limit per minute, the
   * token's single use, the visitor's daily share, then the neurons. Checked in that order, so
   * a rate-limited or replayed request spends nothing. A used-up share answers like a used-up
   * budget: the results stay, in the ranker's order.
   */
  async admitRerank(
    a: {
      readonly subject: string;
      readonly nonce: string;
      readonly expS: number;
      readonly neurons: number;
      readonly perMinute: number;
      readonly perDay: number;
    },
    nowMs: number = Date.now(),
  ): Promise<
    | { readonly status: "ok"; readonly reservation: Reservation }
    | { readonly status: "rate-limited"; readonly resetS: number }
    | { readonly status: "reused" | "budget" }
  > {
    const r = await this.rate(a.subject, 60, a.perMinute, nowMs);
    if (!r.ok) return { status: "rate-limited", resetS: r.resetS };
    if (!(await this.claim(a.nonce, a.expS, nowMs))) return { status: "reused" };
    const day = await this.rate(`${a.subject}:day`, 86_400, a.perDay, nowMs);
    if (!day.ok) return { status: "budget" };
    const reservation = this.reserve("rerank", a.neurons, nowMs);
    return reservation.ok ? { status: "ok", reservation } : { status: "budget" };
  }

  /**
   * Admits one step of a Deep Search run (doc 16 §4), in one round trip. A run's first `plan`
   * creates it: the budget is checked before the visitor's daily count, so a day without
   * budget does not use up their runs. Every `plan` reserves the neurons of the round it
   * starts; `grade` and `explain` draw on that. What a run did not spend is returned when it
   * expires (`purge`).
   */
  async admitDeep(
    a: {
      readonly run: string;
      readonly step: DeepStep;
      /** Set for a run's first plan only: who starts it. */
      readonly start?: { readonly subject: string; readonly perDay: number };
      readonly expS: number;
      /** Neurons to reserve (plan only). */
      readonly neurons: number;
    },
    nowMs: number = Date.now(),
  ): Promise<
    | { readonly status: "ok" }
    | { readonly status: "rate-limited"; readonly resetS: number }
    | { readonly status: "budget" | "run-limit" | "expired" }
  > {
    if (!validReservation("deep", a.neurons) || !Object.hasOwn(DEEP_STEP_LIMITS, a.step)) {
      throw new RangeError("budget: bad deep step");
    }
    if (a.expS * 1000 < nowMs) return { status: "expired" };
    if (a.start !== undefined) {
      if (this.used(utcDay(nowMs), "deep") + a.neurons > BUCKETS.deep) return { status: "budget" };
      const r = await this.rate(a.start.subject, 86_400, a.start.perDay, nowMs);
      if (!r.ok) return { status: "rate-limited", resetS: r.resetS };
    }
    const row = this.sql
      .exec<{ n: number }>(`SELECT ${a.step} AS n FROM runs WHERE id = ?`, a.run)
      .toArray()[0];
    if ((row === undefined) !== (a.start !== undefined)) return { status: "expired" };
    if (row !== undefined && row.n >= DEEP_STEP_LIMITS[a.step]) return { status: "run-limit" };
    if (a.step === "plan") {
      const r = this.reserve("deep", a.neurons, nowMs);
      if (!r.ok) return { status: "budget" };
      this.sql.exec(
        `INSERT INTO runs (id, exp, day, reserved) VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT (id) DO UPDATE SET reserved = reserved + ?4`,
        a.run,
        a.expS,
        r.day,
        a.neurons,
      );
      await this.purgeAt(a.expS * 1000 + 1000);
    }
    this.sql.exec(`UPDATE runs SET ${a.step} = ${a.step} + 1 WHERE id = ?`, a.run);
    return { status: "ok" };
  }

  /** Records what a step of a run cost. After the run expired, it is charged to today. */
  spendDeep(run: string, neurons: number, nowMs: number = Date.now()): void {
    if (!validReservation("deep", neurons)) throw new RangeError("budget: bad deep cost");
    const known = this.sql
      .exec("UPDATE runs SET spent = spent + ? WHERE id = ? RETURNING id", neurons, run)
      .toArray();
    if (known.length === 0) this.add(utcDay(nowMs), "deep", neurons);
  }

  /** Make sure an alarm fires by `atMs` to purge expired nonces and counters. */
  private async purgeAt(atMs: number): Promise<void> {
    const current = await this.ctx.storage.getAlarm();
    if (current === null || current > atMs) await this.ctx.storage.setAlarm(atMs);
  }

  /** Purge expired rows; reschedule for the next expiry if any rows remain. */
  override async alarm(): Promise<void> {
    await this.purge(Date.now());
  }

  /** The alarm's work, callable with a test clock. Returns the rows left. */
  async purge(nowMs: number): Promise<{ nonces: number; rates: number }> {
    const nowS = Math.floor(nowMs / 1000);
    this.sql.exec("DELETE FROM nonces WHERE exp < ?", nowS);
    this.sql.exec("DELETE FROM rates WHERE until <= ?", nowS);
    const ended = this.sql
      .exec<{ day: string; reserved: number; spent: number }>(
        "DELETE FROM runs WHERE exp < ? RETURNING day, reserved, spent",
        nowS,
      )
      .toArray();
    for (const r of ended) this.add(r.day, "deep", r.spent - r.reserved);
    const next = this.sql
      .exec<{ t: number | null }>(
        "SELECT min(t) AS t FROM (SELECT min(exp) AS t FROM nonces UNION ALL SELECT min(until) AS t FROM rates UNION ALL SELECT min(exp) AS t FROM runs)",
      )
      .one().t;
    if (next !== null) await this.ctx.storage.setAlarm(next * 1000 + 1000);
    const count = (table: string) =>
      this.sql.exec<{ c: number }>(`SELECT count(*) AS c FROM ${table}`).one().c;
    return { nonces: count("nonces"), rates: count("rates") };
  }
}

export function budget(env: Env): DurableObjectStub<BudgetDO> {
  return env.BUDGET.get(env.BUDGET.idFromName("global"));
}

export const SHARE_TTL_MS = 30_000;

/**
 * Below this many neurons a rerank cannot be paid for (a full top-25 request reserves about
 * 0.8), so the share counts as 0 and no token is issued: a token the budget then refuses
 * costs the visitor a wasted round trip.
 */
export const RERANK_MIN_NEURONS = 1;

/** Share (0..1) of the rerank budget left in `s`, counting borrowable `reserve` after 18:00. */
export function rerankShare(
  s: Record<Bucket, { used: number; cap: number }>,
  nowMs: number,
): number {
  let left = Math.max(0, s.rerank.cap - s.rerank.used);
  if (new Date(nowMs).getUTCHours() >= BORROW_AFTER_UTC_HOUR) {
    left += Math.max(0, s.reserve.cap - s.reserve.used);
  }
  return left < RERANK_MIN_NEURONS ? 0 : Math.min(1, left / s.rerank.cap);
}
let shareCache: { at: number; share: number } | null = null;

/**
 * Remaining share (0..1) of today's rerank budget, cached per isolate for 30 s so a search
 * does not pay a Durable Object call. Borrowable `reserve` counts after 18:00 UTC. On error,
 * 0: no rerank token is issued.
 */
export async function rerankShareLeft(env: Env, nowMs: number = Date.now()): Promise<number> {
  if (shareCache !== null && nowMs - shareCache.at < SHARE_TTL_MS) return shareCache.share;
  let share = 0;
  try {
    share = rerankShare(await budget(env).snapshot(nowMs), nowMs);
  } catch (e) {
    console.warn(
      JSON.stringify({ level: "warn", msg: "budget snapshot failed", error: String(e) }),
    );
  }
  shareCache = { at: nowMs, share };
  return share;
}

/** Tests only. */
export function resetShareCache(): void {
  shareCache = null;
}
