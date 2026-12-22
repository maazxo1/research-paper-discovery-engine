// Spike 04 driver: one query-sized and one batch-sized call per model; prints response metadata.
import { readFileSync } from "node:fs";

const BASE = "https://rpde-spike-ai.maazmalikmm7.workers.dev";
const papers = JSON.parse(
  readFileSync(new URL("../../data/spike/arxiv-1000.json", import.meta.url)),
);
const docs = papers.slice(0, 16).map((p) => `${p.title}. ${p.abstract}`);
const post = async (path, body) =>
  (await fetch(BASE + path, { method: "POST", body: JSON.stringify(body) })).json();

for (const model of ["bge-m3", "qwen3-0.6b", "embeddinggemma"]) {
  const q = await post("/embed", {
    model,
    texts: ["graph neural networks for citation recommendation"],
  });
  const d = await post("/embed", { model, texts: docs });
  console.log(JSON.stringify({ model, query: q, docs16: d }));
}
const rr = await post("/rerank", {
  model: "bge-reranker-base",
  query: "graph neural networks for citation recommendation",
  contexts: papers.slice(0, 50).map((p) => `${p.title}. ${p.abstract}`.slice(0, 1200)),
});
console.log(
  JSON.stringify({
    rerank: { ...rr, out: undefined, first: JSON.stringify(rr.out).slice(0, 300) },
  }),
);
