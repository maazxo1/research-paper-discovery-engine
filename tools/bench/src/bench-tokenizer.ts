// Phase 1 step 1.1: analyzer throughput (builder) and query latency (Worker hot path).
import { readFileSync } from "node:fs";
import { analyze, analyzeQuery } from "@rpde/tokenizer";

const { papers } = JSON.parse(
  readFileSync(
    new URL("../../../packages/tokenizer/test/fixtures/arxiv-200.json", import.meta.url),
    "utf8",
  ),
) as { papers: { title: string; abstract: string }[] };
const docs = papers.map((p) => `${p.title}\n${p.abstract}`);

for (let i = 0; i < 3; i++) for (const d of docs) analyze(d); // warm-up (JIT + stem cache)
let tokens = 0;
let words = 0;
const t0 = performance.now();
const rounds = 20;
for (let r = 0; r < rounds; r++) {
  for (const d of docs) {
    tokens += analyze(d).length;
    words += d.split(/\s+/).length;
  }
}
const ms = performance.now() - t0;
console.log(
  `build path: ${((words / ms) * 1000).toFixed(0)} words/s, ${((tokens / ms) * 1000).toFixed(0)} terms/s`,
);
console.log(
  `  1M papers × ~${Math.round(words / rounds / docs.length)} words ≈ ${((1e6 * (ms / rounds / docs.length)) / 1000 / 60).toFixed(1)} min`,
);

const queries = [
  "dense passage retrieval for open-domain question answering",
  "GPT-4 hallucination detection",
  "graph neural networks for molecule property prediction",
  "LLMs as judges",
  "U-Net segmentation of MRI",
];
const lat: number[] = [];
for (let r = 0; r < 2000; r++) {
  const q = queries[r % queries.length] as string;
  const s = performance.now();
  analyzeQuery(q);
  lat.push(performance.now() - s);
}
lat.sort((a, b) => a - b);
const pct = (p: number): string => (lat[Math.floor(p * (lat.length - 1))] as number).toFixed(4);
console.log(`query analysis: p50 ${pct(0.5)} ms, p99 ${pct(0.99)} ms (target < 0.05 ms p50)`);
