/**
 * Deterministic CPU guard. Hot loops charge "work units" (postings decoded, vectors scanned,
 * tree nodes visited); when the budget is exhausted, callers stop expanding candidates and the
 * response is flagged `degraded: ["depth"]`. Deterministic, unlike wall-clock time, so CI can
 * assert on it. Spec: docs/06-search-ranking.md §9.
 */
export class WorkGovernor {
  private used = 0;

  constructor(readonly budget: number) {}

  /** Charges `units`; returns false once the budget is exceeded. */
  charge(units: number): boolean {
    this.used += units;
    return this.used <= this.budget;
  }

  get exhausted(): boolean {
    return this.used > this.budget;
  }

  get spent(): number {
    return this.used;
  }
}
