// Spike 04: query-embedding and rerank latency as seen from inside the Worker (12 runs each).
import { readFileSync } from "node:fs";

const BASE = "https://rpde-spike-ai.maazmalikmm7.workers.dev";
const papers = JSON.parse(
  readFileSync(new URL("../../data/spike/arxiv-1000.json", import.meta.url)),
);
const post = async (path, body) =>
  (await fetch(BASE + path, { method: "POST", body: JSON.stringify(body) })).json();
const qs = papers.slice(100, 112).map((p) => p.title.split(" ").slice(0, 6).join(" "));
const stat = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  return { p50: s[Math.floor(s.length / 2)], max: s.at(-1) };
};
for (const model of ["bge-m3", "qwen3-0.6b"]) {
  const ms = [],
    neurons = [];
  for (const q of qs) {
    const r = await post("/embed", { model, texts: [q] });
    ms.push(r.ms);
    neurons.push(r.meta?.meta?.neurons ?? r.meta?.usage?.neurons);
  }
  console.log(
    model,
    "query embed ms",
    stat(ms),
    "neurons/query avg",
    (neurons.reduce((a, b) => a + b, 0) / neurons.length).toFixed(4),
  );
}
const rms = [],
  rn = [];
for (const q of qs.slice(0, 6)) {
  const r = await post("/rerank", {
    model: "bge-reranker-base",
    query: q,
    contexts: papers.slice(200, 225).map((p) => `${p.title}. ${p.abstract}`.slice(0, 1200)),
  });
  rms.push(r.ms);
  rn.push(r.meta.meta.neurons);
}
console.log(
  "rerank top-25 ms",
  stat(rms),
  "neurons avg",
  (rn.reduce((a, b) => a + b, 0) / rn.length).toFixed(3),
);
