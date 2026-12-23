/**
 * Phase-0 Spike 1: does the search hot path fit Workers Free's 10 ms CPU budget?
 *
 * Builds a synthetic 1M-doc workload with the real codecs/ranking code and times each stage
 * of a standard search (docs/06-search-ranking.md §9). Node runs the same V8 engine as workerd,
 * so this is a close proxy; production `cpuTime` must still be confirmed after deploy.
 */
import { cpus } from "node:os";
import { performance } from "node:perf_hooks";
import { deflateRawSync, gunzipSync, gzipSync, inflateRawSync } from "node:zlib";
import {
  ByteReader,
  ByteWriter,
  binarize,
  decodeBP128,
  deltaEncode,
  dotI8,
  encodeBP128,
  hamming,
  matTVec,
  quantizeI8,
  readVarint,
  writeVarint,
} from "@rpde/codecs";
import { type FlatForest, predictBatch, rrf, TopK, WorkGovernor } from "@rpde/ranking";

// ---------- deterministic PRNG ----------
let seed = 0x9e3779b9;
function rand(): number {
  // xorshift32
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return (seed >>> 0) / 0x100000000;
}
const randInt = (n: number) => Math.floor(rand() * n);
const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());

const N_DOCS = 1_000_000;

// ---------- lexical: impact-ordered postings (docs/04 §7.4) ----------
interface TermPostings {
  bytes: Uint8Array;
  df: number;
}

function buildPostings(df: number): TermPostings {
  const ids = new Set<number>();
  while (ids.size < df) ids.add(randInt(N_DOCS));
  // Zipf-ish impacts: most postings low impact, few high.
  const byImpact = new Map<number, number[]>();
  for (const id of ids) {
    const impact = Math.max(1, Math.min(255, Math.floor(255 * rand() ** 3)));
    let arr = byImpact.get(impact);
    if (!arr) {
      arr = [];
      byImpact.set(impact, arr);
    }
    arr.push(id);
  }
  const w = new ByteWriter(df * 2);
  const impacts = [...byImpact.keys()].sort((a, b) => b - a);
  writeVarint(w, impacts.length);
  for (const imp of impacts) {
    const docs = Uint32Array.from((byImpact.get(imp) as number[]).sort((a, b) => a - b));
    w.u8(imp);
    writeVarint(w, docs.length);
    encodeBP128(deltaEncode(docs), w);
  }
  return { bytes: w.finish().slice(), df };
}

const acc = new Uint16Array(N_DOCS); // reused scratch: filled and cleared within one sync section
const touched = new Uint32Array(400_000);
const scratch = new Uint32Array(25_000);

function lexicalSearch(terms: TermPostings[], gov: WorkGovernor, k: number): TopK {
  let nTouched = 0;
  // Score-at-a-time simplified: per term, segments already in descending impact order.
  outer: for (const t of terms) {
    const r = new ByteReader(t.bytes);
    const nSeg = readVarint(r);
    for (let s = 0; s < nSeg; s++) {
      const impact = r.u8();
      const count = readVarint(r);
      if (!gov.charge(count)) break outer;
      r.pos = decodeBP128(t.bytes, r.pos, count, scratch, 0);
      let doc = 0;
      for (let i = 0; i < count; i++) {
        doc += scratch[i] as number;
        const prev = acc[doc] as number;
        if (prev === 0) touched[nTouched++] = doc;
        acc[doc] = prev + impact;
      }
    }
  }
  const top = new TopK(k);
  for (let i = 0; i < nTouched; i++) {
    const d = touched[i] as number;
    top.push(d, acc[d] as number);
    acc[d] = 0;
  }
  return top;
}

// ---------- dense: IVF + binary codes + int8 rescoring (docs/04 §8) ----------
const DIM = 1024;
const PDIM = 256;
const K_CLUSTERS = 4096;
const NPROBE = 14;
const PER_CLUSTER = Math.round(N_DOCS / K_CLUSTERS); // ≈ 244

const proj = Float32Array.from({ length: DIM * PDIM }, () => gauss() / Math.sqrt(DIM));
const centroids = Float32Array.from({ length: K_CLUSTERS * PDIM }, gauss);
const clusters = Array.from({ length: NPROBE }, () => ({
  ids: Uint32Array.from({ length: PER_CLUSTER }, () => randInt(N_DOCS)),
  codes: Uint32Array.from({ length: PER_CLUSTER * 32 }, () => (rand() * 0x100000000) >>> 0),
  vecs: Int8Array.from({ length: PER_CLUSTER * PDIM }, () => randInt(255) - 127),
}));

const qProj = new Float32Array(PDIM);
const qCode = new Uint32Array(32);
const qI8 = new Int8Array(PDIM);

function denseSearch(q: Float32Array, gov: WorkGovernor): TopK {
  matTVec(proj, DIM, PDIM, q, qProj);
  const cTop = new TopK(NPROBE);
  for (let c = 0; c < K_CLUSTERS; c++) {
    let s = 0;
    const base = c * PDIM;
    for (let i = 0; i < PDIM; i++) s += (centroids[base + i] as number) * (qProj[i] as number);
    cTop.push(c, s);
  }
  binarize(q, qCode);
  quantizeI8(qProj, qI8);
  // Clusters are synthetic (we probe the NPROBE prebuilt ones regardless of which centroids won).
  const hTop = new TopK(400);
  const where = new Uint32Array(400 * 0 + NPROBE * PER_CLUSTER);
  let slot = 0;
  for (let c = 0; c < NPROBE; c++) {
    const cl = clusters[c] as (typeof clusters)[number];
    gov.charge(PER_CLUSTER);
    for (let i = 0; i < PER_CLUSTER; i++) {
      const dist = hamming(cl.codes, i * 32, qCode, 0, 32);
      where[slot] = c * PER_CLUSTER + i;
      hTop.push(slot++, -dist);
    }
  }
  const rTop = new TopK(100);
  for (let j = 0; j < hTop.size; j++) {
    const packed = where[hTop.ids[j] as number] as number;
    const c = Math.floor(packed / PER_CLUSTER);
    const i = packed % PER_CLUSTER;
    const cl = clusters[c] as (typeof clusters)[number];
    rTop.push(cl.ids[i] as number, dotI8(cl.vecs, i * PDIM, qI8, 0, PDIM));
  }
  return rTop;
}

// ---------- LTR forest: 120 trees, depth 6 (docs/06 §5.2) ----------
const N_FEAT = 30;
function buildForest(nTrees: number, depth: number): FlatForest {
  const nodesPerTree = 2 ** (depth + 1) - 1;
  const total = nTrees * nodesPerTree;
  const feature = new Int16Array(total);
  const threshold = new Float64Array(total);
  const left = new Int32Array(total);
  const right = new Int32Array(total);
  const defaultLeft = new Uint8Array(total);
  const value = new Float64Array(total);
  const roots = new Int32Array(nTrees);
  for (let t = 0; t < nTrees; t++) {
    const base = t * nodesPerTree;
    roots[t] = base;
    for (let i = 0; i < nodesPerTree; i++) {
      const n = base + i;
      const isLeaf = 2 * i + 1 >= nodesPerTree;
      feature[n] = isLeaf ? -1 : randInt(N_FEAT);
      threshold[n] = rand();
      left[n] = base + 2 * i + 1;
      right[n] = base + 2 * i + 2;
      defaultLeft[n] = rand() < 0.5 ? 1 : 0;
      value[n] = gauss() * 0.1;
    }
  }
  const missing = new Uint8Array(total); // MissingType.none: NaN inputs are treated as 0
  return { nFeatures: N_FEAT, roots, feature, threshold, left, right, defaultLeft, missing, value };
}
const forest = buildForest(120, 6);

// ---------- doc-store decompression variants (docs/04 §5) ----------
const words = Array.from({ length: 5000 }, (_, i) => `w${(i * 2654435761) % 99991}`);
function fakeRecord(): string {
  const len = 160 + randInt(80);
  return Array.from({ length: len }, () => words[Math.floor(rand() ** 2 * words.length)]).join(" ");
}
const records = Array.from({ length: 512 }, () => Buffer.from(fakeRecord()));
const blockGz = gzipSync(Buffer.concat(records), { level: 9 });
const perRecord = records.map((r) => deflateRawSync(r, { level: 9 }));

// ---------- harness ----------
type Stage = "lexical" | "dense" | "fusion" | "ltr" | "docs_block" | "docs_record";
function time<T>(fn: () => T): [T, number] {
  const t0 = performance.now();
  const r = fn();
  return [r, performance.now() - t0];
}

interface Scenario {
  name: string;
  dfs: number[];
  workBudget: number;
}
const scenarios: Scenario[] = [
  // NL question: 6 content terms + 3 bigrams (two long lists already pruned to 20k)
  {
    name: "typical",
    dfs: [20000, 20000, 12000, 6000, 2500, 900, 400, 150, 60],
    workBudget: 200_000,
  },
  // Pathological keyword query: 10 very common terms, all pruned long lists
  { name: "worst", dfs: Array(10).fill(20000), workBudget: 200_000 },
];

const ITER = 200;
const pct = (xs: number[], p: number) =>
  [...xs].sort((a, b) => a - b)[Math.min(xs.length - 1, Math.floor(p * xs.length))] as number;

console.log(`CPU: ${cpus()[0]?.model}  Node ${process.version}`);
console.log(
  `doc block gzip: ${(blockGz.length / 1024).toFixed(0)} KB for 512 records; per-record deflate total ${(perRecord.reduce((s, b) => s + b.length, 0) / 1024).toFixed(0)} KB`,
);

const summary: Record<string, unknown> = {};
for (const sc of scenarios) {
  const terms = sc.dfs.map(buildPostings);
  const timings: Record<Stage | "total", number[]> = {
    lexical: [],
    dense: [],
    fusion: [],
    ltr: [],
    docs_block: [],
    docs_record: [],
    total: [],
  };
  let workUnits = 0;
  let firstTotal = 0;
  for (let it = 0; it < ITER; it++) {
    const gov = new WorkGovernor(sc.workBudget + 50_000);
    const q = Float32Array.from({ length: DIM }, gauss);
    const [lex, tLex] = time(() => lexicalSearch(terms, gov, 300).sorted());
    const [dense, tDense] = time(() => denseSearch(q, gov).sorted());
    const delta = Uint32Array.from({ length: 50 }, () => randInt(N_DOCS));
    const [fused, tFus] = time(() =>
      rrf(
        [
          { name: "lex", ids: lex.ids, weight: 1 },
          { name: "dense", ids: dense.ids, weight: 1 },
          { name: "delta", ids: delta, weight: 0.8 },
        ],
        60,
        150,
      ),
    );
    const xs = Float64Array.from({ length: fused.length * N_FEAT }, rand);
    const out = new Float64Array(fused.length);
    const [visited, tLtr] = time(() => predictBatch(forest, xs, fused.length, out));
    // Snippets for top 20: typical case touches ~4 doc blocks (topic-clustered ids).
    const [, tBlock] = time(() => {
      for (let b = 0; b < 4; b++) gunzipSync(blockGz);
    });
    const [, tRec] = time(() => {
      for (let i = 0; i < 20; i++) inflateRawSync(perRecord[i] as Buffer);
    });
    workUnits = gov.spent + visited;
    const total = tLex + tDense + tFus + tLtr + Math.min(tBlock, tRec);
    if (it === 0) firstTotal = total;
    timings.lexical.push(tLex);
    timings.dense.push(tDense);
    timings.fusion.push(tFus);
    timings.ltr.push(tLtr);
    timings.docs_block.push(tBlock);
    timings.docs_record.push(tRec);
    timings.total.push(total);
  }
  const warm = (k: keyof typeof timings) => timings[k].slice(10);
  const row = Object.fromEntries(
    (Object.keys(timings) as (keyof typeof timings)[]).map((k) => [
      k,
      { p50: +pct(warm(k), 0.5).toFixed(3), p99: +pct(warm(k), 0.99).toFixed(3) },
    ]),
  );
  summary[sc.name] = {
    postings: sc.dfs.reduce((a, b) => a + b, 0),
    workUnits,
    coldFirstTotalMs: +firstTotal.toFixed(2),
    ...row,
  };
  console.log(
    `\n== ${sc.name} (${sc.dfs.reduce((a, b) => a + b, 0)} postings, work units ${workUnits})`,
  );
  console.log(`cold first query total: ${firstTotal.toFixed(2)} ms`);
  console.table(row);
}
console.log(JSON.stringify(summary));
