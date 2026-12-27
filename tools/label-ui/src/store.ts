/**
 * The audit's data: pairs to label (`audit.jsonl`, written by `rpde … judge audit`, judge
 * grades left out so they cannot anchor the labeller) and the labels (`human-labels.jsonl`,
 * append-only). The last label written for a pair wins, so "back" and relabelling never
 * edit the file, and a crash loses at most the answer being typed.
 */
import { appendFileSync, existsSync, readFileSync } from "node:fs";

export interface Pair {
  readonly id: string;
  readonly query: string;
  readonly title: string;
  readonly abstract: string;
}

export interface Label {
  readonly id: string;
  readonly grade: 0 | 1 | 2 | 3;
  readonly at: string;
}

const lines = (path: string): unknown[] =>
  existsSync(path)
    ? readFileSync(path, "utf8")
        .split("\n")
        .filter((l) => l.trim() !== "")
        .map((l) => JSON.parse(l) as unknown)
    : [];

function isPair(x: unknown): x is Pair {
  const p = x as Partial<Pair> | null;
  return (
    typeof p?.id === "string" &&
    typeof p.query === "string" &&
    typeof p.title === "string" &&
    typeof p.abstract === "string"
  );
}

export const isGrade = (g: unknown): g is Label["grade"] =>
  g === 0 || g === 1 || g === 2 || g === 3;

export class AuditStore {
  readonly pairs: readonly Pair[];
  private readonly labels = new Map<string, Label>();
  private readonly ids: ReadonlySet<string>;

  constructor(
    pairsPath: string,
    private readonly labelsPath: string,
    private readonly now: () => Date = () => new Date(),
  ) {
    const raw = lines(pairsPath);
    const pairs: Pair[] = [];
    for (const [i, x] of raw.entries()) {
      if (!isPair(x)) throw new Error(`${pairsPath}:${i + 1}: not a pair`);
      pairs.push(x);
    }
    this.pairs = pairs;
    this.ids = new Set(pairs.map((p) => p.id));
    if (this.ids.size !== pairs.length) throw new Error(`${pairsPath}: duplicate pair ids`);
    for (const x of lines(labelsPath)) {
      const l = x as Partial<Label>;
      if (typeof l.id === "string" && this.ids.has(l.id) && isGrade(l.grade)) {
        this.labels.set(l.id, l as Label);
      }
    }
  }

  get done(): number {
    return this.labels.size;
  }

  grade(id: string): Label["grade"] | null {
    return this.labels.get(id)?.grade ?? null;
  }

  /** Position of the first pair without a label, or `pairs.length` when all are done. */
  firstOpen(): number {
    const i = this.pairs.findIndex((p) => !this.labels.has(p.id));
    return i < 0 ? this.pairs.length : i;
  }

  label(id: string, grade: unknown): Label {
    if (!this.ids.has(id)) throw new RangeError(`unknown pair ${id}`);
    if (!isGrade(grade)) throw new RangeError(`grade must be 0..3, got ${JSON.stringify(grade)}`);
    const l: Label = { id, grade, at: this.now().toISOString() };
    appendFileSync(this.labelsPath, `${JSON.stringify(l)}\n`);
    this.labels.set(id, l);
    return l;
  }
}
