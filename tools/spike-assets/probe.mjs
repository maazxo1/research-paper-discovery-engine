// Spike 02 driver: search-shaped read pattern (x30), subrequest ceiling, range support, repeat reads.
const BASE = "https://rpde-spike-assets.maazmalikmm7.workers.dev";
const get = async (p) => {
  const r = await fetch(BASE + p);
  return { status: r.status, body: await r.json().catch(() => null) };
};
const stat = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  const q = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
  return { p50: q(0.5), p90: q(0.9), max: s.at(-1) };
};

const totals = [],
  w = [[], [], []],
  errs = [];
for (let i = 0; i < 30; i++) {
  const r = await get("/spike/search");
  if (r.status !== 200) {
    errs.push(r);
    continue;
  }
  totals.push(r.body.totalMs);
  for (const [k, x] of r.body.waves.entries()) w[k].push(x.wallMs);
  if (r.body.waves.some((x) => x.non200)) errs.push(r.body);
}
console.log(
  "search pattern (44 reads, 3 waves) total ms",
  stat(totals),
  "waves",
  w.map(stat),
  "errors",
  errs.length,
);
for (const n of [60, 200, 1000, 1100]) {
  const r = await get(`/spike/many?n=${n}`);
  console.log(
    `many n=${n}:`,
    r.status,
    r.body?.error ?? { wallMs: r.body?.wallMs, non200: r.body?.non200 },
  );
}
console.log("range:", JSON.stringify((await get("/spike/range")).body).slice(0, 400));
console.log("same post x5:", JSON.stringify((await get("/spike/same?cat=post&k=5")).body.runs));
console.log("same docs x5:", JSON.stringify((await get("/spike/same?cat=docs&k=5")).body.runs));
