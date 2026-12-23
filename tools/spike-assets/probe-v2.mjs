// Spike 02b driver: v2 read patterns; CPU comes from the wrangler tail capture.
const BASE = "https://rpde-spike-assets.maazmalikmm7.workers.dev";
const stat = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  const q = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
  return { p50: q(0.5), p90: q(0.9), max: s.at(-1) };
};
const run = async (path, n) => {
  const walls = [],
    errs = [];
  for (let i = 0; i < n; i++) {
    const r = await fetch(BASE + path);
    const j = await r.json().catch(() => ({}));
    if (r.status !== 200 || j.error) errs.push(j.error ?? r.status);
    else if (j.totalMs !== undefined) walls.push(j.totalMs);
  }
  console.log(
    path.padEnd(28),
    "worker wall ms",
    walls.length ? stat(walls) : "-",
    "errors",
    errs.length,
    errs[0] ?? "",
  );
};
await run("/spike/v2/noop", 10);
await run("/spike/v2/search?tails=0", 30);
await run("/spike/v2/search?tails=2", 30);
await run("/spike/v2/cold?feat=4", 10);
await run("/spike/v2/cold?feat=16", 5);
await run("/spike/v2/search?tails=2", 30); // second pass: files now partly cached
