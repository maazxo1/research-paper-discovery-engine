/**
 * Fixed-capacity top-k selection with a binary min-heap over typed arrays.
 * O(n log k), allocation-free after construction. Ties keep the earlier-inserted item.
 */
export class TopK {
  readonly ids: Uint32Array;
  readonly scores: Float64Array;
  private n = 0;

  constructor(readonly k: number) {
    if (!Number.isInteger(k) || k <= 0) throw new RangeError(`TopK: invalid k ${k}`);
    this.ids = new Uint32Array(k);
    this.scores = new Float64Array(k);
  }

  get size(): number {
    return this.n;
  }

  /** Smallest retained score, or -Infinity while not full (the admission threshold). */
  get threshold(): number {
    return this.n < this.k ? Number.NEGATIVE_INFINITY : (this.scores[0] as number);
  }

  reset(): void {
    this.n = 0;
  }

  push(id: number, score: number): void {
    if (this.n < this.k) {
      let i = this.n++;
      // sift up
      while (i > 0) {
        const parent = (i - 1) >> 1;
        if ((this.scores[parent] as number) <= score) break;
        this.ids[i] = this.ids[parent] as number;
        this.scores[i] = this.scores[parent] as number;
        i = parent;
      }
      this.ids[i] = id;
      this.scores[i] = score;
      return;
    }
    if (score <= (this.scores[0] as number)) return;
    // replace root, sift down
    let i = 0;
    const n = this.n;
    for (;;) {
      const l = 2 * i + 1;
      if (l >= n) break;
      const r = l + 1;
      const c = r < n && (this.scores[r] as number) < (this.scores[l] as number) ? r : l;
      if ((this.scores[c] as number) >= score) break;
      this.ids[i] = this.ids[c] as number;
      this.scores[i] = this.scores[c] as number;
      i = c;
    }
    this.ids[i] = id;
    this.scores[i] = score;
  }

  /** Returns the retained items sorted by descending score (allocates the result arrays). */
  sorted(): { ids: Uint32Array; scores: Float64Array } {
    const order = Array.from({ length: this.n }, (_, i) => i).sort(
      (a, b) => (this.scores[b] as number) - (this.scores[a] as number),
    );
    return {
      ids: Uint32Array.from(order, (i) => this.ids[i] as number),
      scores: Float64Array.from(order, (i) => this.scores[i] as number),
    };
  }
}
