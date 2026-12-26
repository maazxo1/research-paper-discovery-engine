/**
 * Budget simulation (plan step 3.9, doc 06 §10): replay one synthetic busy day against a real
 * BudgetDO with a controlled clock, the way the Worker drives it, and check the daily neuron
 * budget holds:
 *
 * - no bucket ends the day over its cap (reconciliation replaces estimates exactly);
 * - the degradation order: rerank is refused before any query embedding is, and new-paper
 *   embeddings (`embed_delta`) are never refused;
 * - what BudgetDO recorded matches the neurons the (fake) model reported within 1%;
 * - nonces and rate counters are all purged after the day.
 *
 * The day: 40,000 searches with a daytime peak, queries drawn from a Zipf population (a
 * query already embedded today is a cache hit and costs nothing), rerank asked for when the
 * QPP rule would say so (30% of searches, only while the cached budget share is above 0),
 * 1,500 new papers embedded by the 06:00 ingest in batches of 50, and 20 Deep runs. Costs
 * are the measured rates (spike 04/05b, doc 06 §10) with noise. It runs inside the DO
 * (`runInDurableObject`), so 40k events take seconds, not 80k RPC round trips.
 */
import { env, runInDurableObject } from "cloudflare:test";
import { describe, expect, it } from "vitest";
import {
  BUCKETS,
  type Bucket,
  type BudgetDO,
  type Reservation,
  rerankShare,
  SHARE_TTL_MS,
} from "../src/budget.js";
import { queryReserve } from "../src/embedder.js";
import { rerankReserve } from "../src/search/rerank-route.js";

const DAY = Date.UTC(2027, 0, 15);
const HOUR = 3_600_000;
const SEARCHES = 40_000;
const DISTINCT_QUERIES = 60_000;
const ZIPF_S = 1.0;
const RERANK_SHARE = 0.3;
const NEW_PAPERS = 1_500;
const DELTA_BATCH = 50;
const DEEP_RUNS = 20;

/** Seeded PRNG (mulberry32): the same day every run. */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4_294_967_296;
  };
}

/** Inverse-CDF sampler over ranks 1..n with P(k) ∝ k^-s. */
function zipf(n: number, s: number, rand: () => number): () => number {
  const cdf = new Float64Array(n);
  let sum = 0;
  for (let k = 1; k <= n; k++) {
    sum += k ** -s;
    cdf[k - 1] = sum;
  }
  return () => {
    const u = rand() * sum;
    let lo = 0;
    let hi = n - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if ((cdf[mid] as number) < u) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
}

/** Search times over the day: more traffic in the European/American afternoon. */
function searchTimes(rand: () => number): number[] {
  const weight = (h: number) => 1 + 0.8 * Math.cos(((h - 15) / 24) * 2 * Math.PI);
  const max = 1.8;
  const out: number[] = [];
  while (out.length < SEARCHES) {
    const t = rand() * 24;
    if (rand() * max <= weight(t)) out.push(DAY + Math.floor(t * HOUR));
  }
  return out.sort((a, b) => a - b);
}

type Event =
  | { readonly at: number; readonly kind: "search"; readonly i: number }
  | { readonly at: number; readonly kind: "delta"; readonly papers: number }
  | { readonly at: number; readonly kind: "deep" };

interface Outcome {
  readonly spentActual: Record<Bucket, number>;
  readonly firstRefusal: Partial<Record<"rerank" | "embed_query" | "embed_delta", number>>;
  readonly searches: number;
  readonly embedded: number;
  readonly cacheHits: number;
  readonly denseSkipped: number;
  readonly reranked: number;
  readonly rerankRefused: number;
  readonly borrowedForQueries: number;
  readonly borrowedForRerank: number;
  readonly deltaPapers: number;
  readonly deepRuns: number;
  readonly snapshot: Record<Bucket, { used: number; cap: number }>;
  readonly leftAfterPurge: { nonces: number; rates: number };
}

async function simulateDay(budget: BudgetDO): Promise<Outcome> {
  const rand = rng(20270115);
  const query = zipf(DISTINCT_QUERIES, ZIPF_S, rand);
  const events: Event[] = searchTimes(rand).map((at, i) => ({ at, kind: "search", i }));
  for (let done = 0; done < NEW_PAPERS; done += DELTA_BATCH) {
    events.push({ at: DAY + 6 * HOUR + done * 1000, kind: "delta", papers: DELTA_BATCH });
  }
  for (let r = 0; r < DEEP_RUNS; r++) {
    events.push({ at: DAY + 8 * HOUR + r * 35 * 60_000, kind: "deep" });
  }
  events.sort((a, b) => a.at - b.at);

  const spentActual: Record<Bucket, number> = {
    embed_delta: 0,
    embed_query: 0,
    rerank: 0,
    deep: 0,
    reserve: 0,
  };
  const firstRefusal: Outcome["firstRefusal"] = {};
  const refuse = (k: keyof Outcome["firstRefusal"], at: number) => {
    firstRefusal[k] ??= at;
  };
  /** Charge the actual cost to the bucket the reservation was charged to, as the Worker does. */
  const settle = (r: Reservation, estimate: number, actual: number) => {
    budget.reconcile(r.bucket, r.day, estimate, actual);
    spentActual[r.bucket] += actual;
  };

  const embeddedToday = new Set<number>();
  let share = { at: -Infinity, value: 1 };
  const counts = {
    embedded: 0,
    cacheHits: 0,
    denseSkipped: 0,
    reranked: 0,
    rerankRefused: 0,
    borrowedForQueries: 0,
    borrowedForRerank: 0,
    deltaPapers: 0,
    deepRuns: 0,
  };
  let nonce = 0;

  for (const e of events) {
    if (e.kind === "delta") {
      const estimate = e.papers * 0.23 * 1.25;
      const r = budget.reserve("embed_delta", estimate, e.at);
      if (!r.ok) {
        refuse("embed_delta", e.at);
        continue;
      }
      settle(r, estimate, e.papers * (0.2 + 0.06 * rand()));
      counts.deltaPapers += e.papers;
      continue;
    }
    if (e.kind === "deep") {
      const r = budget.reserve("deep", 270, e.at);
      if (r.ok) {
        settle(r, 270, 150 + 100 * rand());
        counts.deepRuns++;
      }
      continue;
    }

    // A search: embed the query unless it was already embedded today (isolate LRU or D1).
    const q = query();
    const text = `synthetic query number ${q} about ${q % 97 === 0 ? "a much longer natural language question" : "a topic"}`;
    if (embeddedToday.has(q)) {
      counts.cacheHits++;
    } else {
      const estimate = queryReserve(text);
      const r = budget.reserve("embed_query", estimate, e.at);
      if (r.ok) {
        if (r.bucket !== "embed_query") counts.borrowedForQueries++;
        settle(r, estimate, rand() < 0.7 ? 0.031 : 0.047);
        embeddedToday.add(q);
        counts.embedded++;
      } else {
        refuse("embed_query", e.at);
        counts.denseSkipped++;
      }
    }

    // Rerank: the rank step reads the budget share (cached 30 s per isolate) before issuing
    // a token; the rerank call then admits through the DO.
    if (rand() >= RERANK_SHARE) continue;
    if (e.at - share.at >= SHARE_TTL_MS) {
      share = { at: e.at, value: rerankShare(budget.snapshot(e.at), e.at) };
    }
    if (!(share.value > 0)) continue; // QPP: skip-budget, no token issued
    const texts = Array.from({ length: 25 }, (_, k) => `title ${k} `.padEnd(320, "x"));
    const estimate = rerankReserve(text, texts);
    const admit = await budget.admitRerank(
      {
        subject: `ip:${Math.floor(rand() * 5000)}`,
        nonce: `n${nonce++}`,
        expS: Math.floor(e.at / 1000) + 120,
        neurons: estimate,
        perMinute: 30,
        perDay: 1000,
      },
      e.at,
    );
    if (admit.status !== "ok") {
      if (admit.status === "budget") {
        refuse("rerank", e.at);
        counts.rerankRefused++;
      }
      continue;
    }
    if (admit.reservation.bucket !== "rerank") counts.borrowedForRerank++;
    settle(admit.reservation, estimate, 0.75 + 0.3 * rand());
    counts.reranked++;
  }

  const snapshot = budget.snapshot(DAY + 23 * HOUR + 59 * 60_000);
  const leftAfterPurge = await budget.purge(DAY + 24 * HOUR + 10 * 60_000);
  return {
    spentActual,
    firstRefusal,
    searches: SEARCHES,
    ...counts,
    snapshot,
    leftAfterPurge,
  };
}

describe("a busy day against the daily neuron budget", () => {
  it("holds every cap, degrades rerank first, protects new papers and reconciles", async () => {
    const stub = env.BUDGET.get(env.BUDGET.idFromName("budget-sim"));
    const out = await runInDurableObject(stub, (instance: BudgetDO) => simulateDay(instance));
    console.log(
      JSON.stringify(
        {
          ...out,
          spentActual: Object.fromEntries(
            Object.entries(out.spentActual).map(([b, v]) => [b, Number(v.toFixed(2))]),
          ),
          firstRefusal: Object.fromEntries(
            Object.entries(out.firstRefusal).map(([b, t]) => [b, new Date(t).toISOString()]),
          ),
        },
        null,
        1,
      ),
    );

    // No bucket ends over its cap: every estimate is an upper bound, so reconciliation only
    // lowers what a bucket holds.
    for (const [b, { used, cap }] of Object.entries(out.snapshot)) {
      expect(used, b).toBeLessThanOrEqual(cap + 1e-9);
    }
    const total = Object.values(out.snapshot).reduce((s, x) => s + x.used, 0);
    expect(total).toBeLessThanOrEqual(10_000);

    // Reconciliation drift: what the DO holds vs what the model reported, per bucket.
    for (const b of Object.keys(BUCKETS) as Bucket[]) {
      const held = out.snapshot[b].used;
      const actual = out.spentActual[b];
      expect(Math.abs(held - actual), b).toBeLessThanOrEqual(Math.max(0.01 * actual, 1e-6));
    }

    // Degradation order: new papers are never refused; rerank goes before query embeddings.
    expect(out.firstRefusal.embed_delta).toBeUndefined();
    expect(out.deltaPapers).toBe(NEW_PAPERS);
    expect(out.deepRuns).toBe(DEEP_RUNS);
    expect(out.firstRefusal.rerank).toBeDefined(); // the day is busy enough to test the order
    if (out.firstRefusal.embed_query !== undefined) {
      expect(out.firstRefusal.rerank as number).toBeLessThan(out.firstRefusal.embed_query);
      // Query embeddings only fail once rerank has nothing left to lend.
      expect(out.snapshot.rerank.cap - out.snapshot.rerank.used).toBeLessThan(0.1);
    }

    // Tokens are issued only while a rerank can be paid for: the few refusals are the
    // searches inside one 30 s share-cache window as the bucket runs dry.
    expect(out.rerankRefused).toBeLessThan(0.02 * out.reranked);

    // Every nonce and rate window expires by the end of the day.
    expect(out.leftAfterPurge).toEqual({ nonces: 0, rates: 0 });
  }, 120_000);
});

describe("rerankShare", () => {
  const snap = (rerankUsed: number, reserveUsed = 0) => ({
    embed_delta: { used: 0, cap: BUCKETS.embed_delta },
    embed_query: { used: 0, cap: BUCKETS.embed_query },
    rerank: { used: rerankUsed, cap: BUCKETS.rerank },
    deep: { used: 0, cap: BUCKETS.deep },
    reserve: { used: reserveUsed, cap: BUCKETS.reserve },
  });
  const noon = DAY + 12 * HOUR;
  const evening = DAY + 19 * HOUR;

  it("is the unspent share, and 0 once a rerank can no longer be paid for", () => {
    expect(rerankShare(snap(0), noon)).toBe(1);
    expect(rerankShare(snap(BUCKETS.rerank / 2), noon)).toBe(0.5);
    expect(rerankShare(snap(BUCKETS.rerank - 0.5), noon)).toBe(0);
    expect(rerankShare(snap(BUCKETS.rerank + 3), noon)).toBe(0); // reconciled over the cap
  });

  it("counts the borrowable reserve only after 18:00 UTC", () => {
    expect(rerankShare(snap(BUCKETS.rerank), noon)).toBe(0);
    expect(rerankShare(snap(BUCKETS.rerank), evening)).toBeCloseTo(
      BUCKETS.reserve / BUCKETS.rerank,
    );
    expect(rerankShare(snap(0, 0), evening)).toBe(1); // capped at 1
  });
});
