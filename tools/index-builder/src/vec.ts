/** Growable typed vectors: millions of numbers without a JavaScript object per entry. */
export class U32Vec {
  private data: Uint32Array;
  length = 0;

  constructor(capacity = 1024) {
    this.data = new Uint32Array(Math.max(1, capacity));
  }

  push(v: number): void {
    if (this.length === this.data.length) {
      const next = new Uint32Array(this.data.length * 2);
      next.set(this.data);
      this.data = next;
    }
    this.data[this.length++] = v;
  }

  get(i: number): number {
    return this.data[i] as number;
  }

  add(i: number, by: number): void {
    this.data[i] = (this.data[i] as number) + by;
  }

  /** The filled part; valid until the next `push`. */
  view(): Uint32Array {
    return this.data.subarray(0, this.length);
  }
}
