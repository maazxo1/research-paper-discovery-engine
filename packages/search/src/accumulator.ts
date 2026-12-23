/**
 * Score accumulator for score-at-a-time evaluation: open addressing over typed arrays,
 * reused across requests (an isolate serves one request at a time per accumulator), so the
 * hot loop allocates nothing. Capacity is fixed; when it is full, new documents are dropped
 * (their postings are the lowest-impact ones still unread, because segments arrive in
 * descending impact order) and `overflowed` is set.
 */
const EMPTY = -1;

export class Accumulator {
  private readonly keys: Int32Array;
  readonly scores: Float32Array;
  readonly titleHits: Uint8Array;
  private readonly mask: number;
  /** Slots in use, in insertion order (for iteration and O(used) reset). */
  private readonly used: Uint32Array;
  private nUsed = 0;
  private readonly maxUsed: number;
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

  reset(): void {
    for (let i = 0; i < this.nUsed; i++) {
      const s = this.used[i] as number;
      this.keys[s] = EMPTY;
      this.scores[s] = 0;
      this.titleHits[s] = 0;
    }
    this.nUsed = 0;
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

  add(doc: number, score: number, inTitle: boolean): void {
    const s = this.slot(doc);
    if (s < 0) return;
    this.scores[s] = (this.scores[s] as number) + score;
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
}
