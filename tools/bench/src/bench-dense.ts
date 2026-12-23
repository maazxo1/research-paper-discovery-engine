/**
 * CPU of the dense path (ADR-027): centroid probing and asymmetric code scoring, at the
 * sample's size (213 clusters) and at 1M papers (~2,050 clusters), 8 and 12 probes of ~488
 * docs. Run: pnpm --filter @rpde/bench bench:dense
 */
import { type Centroids, CODE_BYTES } from "@rpde/index-format";
import { TopK } from "@rpde/ranking";
import { CodeScorer, centroidScores, chooseProbes } from "@rpde/search";

const DIM = 1024;
const PER = 488;
let seed = 1;
const rand = (): number => {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 2 ** 32;
};
const q = Float32Array.from({ length: DIM }, () => rand() - 0.5);

function cents(k: number): Centroids {
  return {
    k,
    dim: DIM,
    scale: Float32Array.from({ length: k }, () => 0.001 + rand() * 0.001),
    c: Int8Array.from({ length: k * DIM }, () => Math.floor(rand() * 255) - 127),
    firstDoc: Uint32Array.from({ length: k + 1 }, (_, i) => i * PER),
  };
}

function time(label: string, runs: number, fn: () => unknown): void {
  for (let i = 0; i < 20; i++) fn(); // warm up the JIT
  const ms: number[] = [];
  for (let i = 0; i < runs; i++) {
    const t = performance.now();
    fn();
    ms.push(performance.now() - t);
  }
  ms.sort((a, b) => a - b);
  const p = (x: number): string => (ms[Math.floor(x * (ms.length - 1))] as number).toFixed(3);
  console.log(`${label.padEnd(46)} p50 ${p(0.5)} ms   p99 ${p(0.99)} ms`);
}

for (const k of [213, 2050]) {
  const cs = cents(k);
  time(`centroid scores, K=${k}`, 300, () => centroidScores(cs, q));
  time(`chooseProbes (scores + top 12), K=${k}`, 300, () =>
    chooseProbes(cs, q, { minProbes: 8, maxProbes: 12, maxReads: 12, maxBytes: 750 * 1024 }),
  );
}
time("CodeScorer table build", 300, () => new CodeScorer(q));
for (const probes of [8, 12]) {
  const n = probes * PER;
  const codes = Uint8Array.from({ length: n * CODE_BYTES }, () => Math.floor(rand() * 256));
  time(`table build + score ${n} codes + top 100`, 300, () => {
    const s = new CodeScorer(q);
    const top = new TopK(100);
    for (let d = 0; d < n; d++) top.push(d, s.score(codes, d * CODE_BYTES));
    return top.sorted();
  });
}
