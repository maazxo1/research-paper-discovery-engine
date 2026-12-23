/**
 * Score accumulator for score-at-a-time evaluation: open addressing over typed arrays,
 * reused across requests, so the hot loop allocates nothing. Capacity is fixed; when it is
 * full, new documents are dropped (their postings are the lowest-impact ones still unread,
 * because segments arrive in descending impact order) and `overflowed` is set.
 *
 * Scores are sums of quantised impacts (integers 1–255), so they are small non-negative
 * integers, exact in float32 up to 2^24. Rank statistics therefore use a counting histogram
 * over score values: one pass over the accumulated documents, no heap (doc 06 §3.1).
 *
 * One accumulator serves one search at a time. A Workers isolate can interleave requests at
 * every `await`, so the Worker takes accumulators from an `AccumulatorPool`, never a shared
 * module-level instance.
 */
const EMPTY = -1;

export interface RankedDocs {
  /** Best first; equal scores by ascending doc id. */
  readonly ids: Uint32Array;
  readonly scores: Float64Array;
  readonly titleHits: Uint8Array;
}

export class Accumulator {
  private readonly keys: Int32Array;
  readonly scores: Float32Array;
  readonly titleHits: Uint8Array;
  private readonly mask: number;
  /** Slots in use, in insertion order (for iteration and O(used) reset). */
  private readonly used: Uint32Array;
  private nUsed = 0;
  private readonly maxUsed: number;
  private top = 0;
  overflowed = false;

  constructor(capacityLog2 = 19) {
    const cap = 1 << capacityLog2;
    this.keys = new Int32Array(cap).fill(EMPTY);
    this.scores = new Float32Array(cap);
    this.titleHits = new Uint8Array(cap);
    this.used = new Uint32Array(cap);
    this.mask = cap - 1;
    this.maxUsed = Math.floor(cap * 0.7); // keep probe chains short
  }

  get size(): number {
    return this.nUsed;
  }

  /** Highest score of any accumulated document (0 when empty). */
  get maxScore(): number {
    return this.top;
  }

  reset(): void {
    for (let i = 0; i < this.nUsed; i++) {
      const s = this.used[i] as number;
      this.keys[s] = EMPTY;
      this.scores[s] = 0;
      this.titleHits[s] = 0;
    }
    this.nUsed = 0;
    this.top = 0;
    this.overflowed = false;
  }

  /** Slot of `doc`, inserting it if absent; -1 when the table is full. */
  private slot(doc: number): number {
    let h = Math.imul(doc, 0x9e3779b1) >>> 0;
    for (;;) {
      const s = h & this.mask;
      const k = this.keys[s] as number;
      if (k === doc) return s;
      if (k === EMPTY) {
        if (this.nUsed >= this.maxUsed) {
          this.overflowed = true;
          return -1;
        }
        this.keys[s] = doc;
        this.used[this.nUsed++] = s;
        return s;
      }
      h++;
    }
  }

  /** Adds an integer impact to `doc`'s score. */
  add(doc: number, impact: number, inTitle: boolean): void {
    const s = this.slot(doc);
    if (s < 0) return;
    const v = (this.scores[s] as number) + impact;
    this.scores[s] = v;
    if (v > this.top) this.top = v;
    if (inTitle && (this.titleHits[s] as number) < 255)
      this.titleHits[s] = (this.titleHits[s] as number) + 1;
  }

  /** Calls `fn(doc, score, titleHits)` for every accumulated document. */
  forEach(fn: (doc: number, score: number, titleHits: number) => void): void {
    for (let i = 0; i < this.nUsed; i++) {
      const s = this.used[i] as number;
      fn(this.keys[s] as number, this.scores[s] as number, this.titleHits[s] as number);
    }
  }

  /** Count of accepted documents per score value (index = score). */
  private histogram(accept: ((doc: number) => boolean) | undefined): Uint32Array {
    const hist = new Uint32Array(this.top + 1);
    for (let i = 0; i < this.nUsed; i++) {
      const s = this.used[i] as number;
      if (accept !== undefined && !accept(this.keys[s] as number)) continue;
      const v = this.scores[s] as number;
      hist[v] = (hist[v] as number) + 1;
    }
    return hist;
  }

  /**
   * The `rank`-th and `rank+1`-th best accepted scores (1-based), each -Infinity when fewer
   * documents than that are accepted. Exact: equal to sorting all accepted scores.
   */
  rankScores(
    rank: number,
    accept?: (doc: number) => boolean,
  ): { readonly at: number; readonly next: number } {
    const hist = this.histogram(accept);
    let at = Number.NEGATIVE_INFINITY;
    let seen = 0;
    for (let v = hist.length - 1; v >= 0; v--) {
      const c = hist[v] as number;
      if (c === 0) continue;
      seen += c;
      if (at === Number.NEGATIVE_INFINITY && seen >= rank) at = v;
      if (seen >= rank + 1) return { at, next: v };
    }
    return { at, next: Number.NEGATIVE_INFINITY };
  }

  /**
   * The `k` best accepted documents, best first; equal scores by ascending doc id (also at
   * the cut-off, so the result does not depend on insertion order).
   */
  topK(k: number, accept?: (doc: number) => boolean): RankedDocs {
    if (k <= 0) {
      return { ids: new Uint32Array(0), scores: new Float64Array(0), titleHits: new Uint8Array(0) };
    }
    const cut = this.rankScores(k, accept).at;
    const slots: number[] = [];
    for (let i = 0; i < this.nUsed; i++) {
      const s = this.used[i] as number;
      if ((this.scores[s] as number) < cut) continue;
      if (accept !== undefined && !accept(this.keys[s] as number)) continue;
      slots.push(s);
    }
    slots.sort(
      (a, b) =>
        (this.scores[b] as number) - (this.scores[a] as number) ||
        (this.keys[a] as number) - (this.keys[b] as number),
    );
    const n = Math.min(k, slots.length);
    const ids = new Uint32Array(n);
    const scores = new Float64Array(n);
    const titleHits = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const s = slots[i] as number;
      ids[i] = this.keys[s] as number;
      scores[i] = this.scores[s] as number;
      titleHits[i] = this.titleHits[s] as number;
    }
    return { ids, scores, titleHits };
  }
}

/**
 * Accumulators for concurrent searches in one isolate: each search acquires one and releases
 * it when done, so interleaved requests never share one. Allocating and clearing a 2^18-slot
 * accumulator costs ~1 ms of CPU, which reuse saves on every request after the first.
 */
export class AccumulatorPool {
  private readonly free: Accumulator[] = [];

  constructor(
    private readonly capacityLog2 = 18,
    private readonly maxIdle = 4,
  ) {}

  acquire(): Accumulator {
    return this.free.pop() ?? new Accumulator(this.capacityLog2);
  }

  release(acc: Accumulator): void {
    if (this.free.length < this.maxIdle) this.free.push(acc);
  }
}
