// Spike 07 client: open a WebSocket, start an alarm-driven run with long gaps (so the DO can
// hibernate), record every pushed message, ping mid-run, then fetch the server-side step log.
const BASE = "rpde-spike-do.maazmalikmm7.workers.dev";
const id = `run-${Date.now()}`;
const steps = Number(process.argv[2] ?? 4),
  gapMs = Number(process.argv[3] ?? 20000);
const t0 = Date.now(),
  log = [];
const ws = new WebSocket(`wss://${BASE}/run/${id}/ws`);
await new Promise((res, rej) => {
  ws.onopen = res;
  ws.onerror = rej;
});
ws.onmessage = (e) => log.push({ t: Date.now() - t0, ...JSON.parse(e.data) });
ws.onclose = (e) => log.push({ t: Date.now() - t0, closed: e.code });
console.log(
  await (
    await fetch(`https://${BASE}/run/${id}/start?steps=${steps}&gapMs=${gapMs}`, { method: "POST" })
  ).json(),
);
setTimeout(() => ws.send("ping-after-idle"), gapMs * 1.5);
await new Promise((res) => {
  const iv = setInterval(() => {
    if (log.some((m) => m.done) && log.some((m) => m.echo)) {
      clearInterval(iv);
      res();
    }
  }, 200);
  setTimeout(res, steps * gapMs + 30000);
});
ws.close(1000);
console.log("client log:", JSON.stringify(log, null, 0));
const st = await (await fetch(`https://${BASE}/run/${id}/status`)).json();
console.log("server steps:");
for (const s of st.steps)
  console.log(
    ` step ${s.step}: alarm lateness ${s.fired_at - s.scheduled_at} ms, sockets ${s.sockets}, object constructed ${new Date(s.constructed_at).toISOString().slice(11, 23)}`,
  );
