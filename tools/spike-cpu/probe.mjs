// Client for the CPU diagnosis Worker: replays LitSearch queries stage by stage and reads
// Cloudflare's cpuTime per request from `wrangler tail`. Usage, from tools/spike-cpu:
//   node probe.mjs --base https://rpde-spike-cpu.<account>.workers.dev [--n 40]
// Writes ../../docs/spikes/data/spike-cpu-stages.json. No Workers AI calls (vectors are local).
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  options: { base: { type: "string" }, n: { type: "string", default: "40" } },
});
if (!values.base) throw new Error("--base is required");
const base = values.base.replace(/\/$/, "");
const repo = resolve(import.meta.dirname, "../..");
const evalDir = join(repo, "out/sample/eval");
const queries = readFileSync(join(evalDir, "queries.jsonl"), "utf8")
  .trim()
  .split("\n")
  .map((l) => JSON.parse(l));

function npyRows(buf) {
  const hlen = buf.readUInt16LE(8);
  const header = buf.subarray(10, 10 + hlen).toString("latin1");
  const [, rows, cols] = /\((\d+),\s*(\d+)\)/.exec(header).map(Number);
  const data = buf.subarray(10 + hlen);
  return (i) => Buffer.from(data.subarray(i * cols * 4, (i + 1) * cols * 4)).toString("base64");
}
const vecOf = npyRows(readFileSync(join(evalDir, "query-vectors.f32.npy")));

const events = [];
const tail = spawn("npx", ["wrangler", "tail", "rpde-spike-cpu", "--format", "json"], {
  cwd: import.meta.dirname,
  shell: process.platform === "win32",
  stdio: ["ignore", "pipe", "inherit"],
});
let buf = "";
tail.stdout.setEncoding("utf8");
tail.stdout.on("data", (chunk) => {
  buf += chunk;
  // wrangler prints pretty-printed JSON objects back to back: split on top-level braces.
  let depth = 0;
  let start = -1;
  let inStr = false;
  let esc = false;
  let cut = 0;
  for (let i = 0; i < buf.length; i++) {
    const c = buf[i];
    if (inStr) {
      if (esc) esc = false;
      else if (c === "\\") esc = true;
      else if (c === '"') inStr = false;
      continue;
    }
    if (c === '"') inStr = true;
    else if (c === "{") {
      if (depth === 0) start = i;
      depth++;
    } else if (c === "}") {
      depth--;
      if (depth === 0 && start >= 0) {
        try {
          events.push(JSON.parse(buf.slice(start, i + 1)));
        } catch {}
        cut = i + 1;
      }
    }
  }
  buf = buf.slice(cut);
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
await sleep(8000);

let seq = 0;
const sent = [];
async function call(stage, opts = {}) {
  const id = `${Date.now().toString(36)}-${seq++}`;
  const qs = new URLSearchParams({ id, ...(opts.params ?? {}) });
  const res = await fetch(`${base}/d/${stage}?${qs}`, {
    method: opts.body ? "POST" : "GET",
    headers: opts.body ? { "content-type": "application/json" } : {},
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const text = await res.text();
  sent.push({
    id,
    stage: opts.params?.upto ?? stage,
    status: res.status,
    body: text.slice(0, 120),
  });
}

const n = Number(values.n);
for (let i = 0; i < 15; i++) await call("noop");
for (let i = 0; i < 15; i++) await call("open");
for (let i = 0; i < 15; i++) await call("feat", { params: { n: "2" } });
for (let i = 0; i < n; i++) {
  const body = { q: queries[i].query, vec: vecOf(i) };
  for (const upto of ["plan", "reads", "lex", "dense", "both"]) {
    await call("stage", { params: { upto }, body });
  }
}
await sleep(15000);
if (process.platform === "win32") spawn("taskkill", ["/pid", String(tail.pid), "/T", "/F"]);
else tail.kill();

const byId = new Map();
for (const e of events) {
  for (const l of e.logs ?? []) {
    try {
      const m = JSON.parse(l.message?.[0] ?? "");
      if (m.id) byId.set(m.id, { ...m, cpu: e.cpuTime, wall: e.wallTime, outcome: e.outcome });
    } catch {}
  }
}
const pct = (xs, q) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length === 0 ? null : s[Math.floor(q * (s.length - 1))];
};
const stages = {};
for (const s of sent) {
  const m = byId.get(s.id);
  const k = m?.cold ? `${s.stage} (cold)` : s.stage;
  stages[k] ??= { cpu: [], fail: 0, unmatched: 0 };
  if (s.status !== 200) stages[k].fail++;
  if (m) stages[k].cpu.push(m.cpu);
  else stages[k].unmatched++;
}
const report = Object.fromEntries(
  Object.entries(stages).map(([k, v]) => [
    k,
    {
      n: v.cpu.length,
      p50: pct(v.cpu, 0.5),
      p90: pct(v.cpu, 0.9),
      max: pct(v.cpu, 1),
      fail: v.fail,
      unmatched: v.unmatched,
    },
  ]),
);
console.table(report);
const out = join(repo, "docs/spikes/data");
mkdirSync(out, { recursive: true });
writeFileSync(
  join(out, "spike-cpu-stages.json"),
  `${JSON.stringify({ when: new Date().toISOString(), base, n, report }, null, 1)}\n`,
);
process.exit(0);
