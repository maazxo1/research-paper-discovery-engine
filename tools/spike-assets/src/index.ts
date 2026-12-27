/**
 * Phase-0 spike 02: how the search path's static-asset reads behave on Workers Free.
 * Date.now() only advances across I/O in Workers, which is exactly the wall time we want here.
 */
interface Env {
  ASSETS: Fetcher;
}
type Entry = [category: string, path: string, bytes: number];

let manifest: Map<string, Entry[]> | null = null;
const ORIGIN = "https://assets.local";

async function getManifest(env: Env): Promise<Map<string, Entry[]>> {
  if (manifest) return manifest;
  const res = await env.ASSETS.fetch(new Request(`${ORIGIN}/idx/manifest.json`));
  const { files } = (await res.json()) as { files: Entry[] };
  const byCat = new Map<string, Entry[]>();
  for (const f of files) {
    const list = byCat.get(f[0]) ?? [];
    list.push(f);
    byCat.set(f[0], list);
  }
  manifest = byCat;
  return byCat;
}

function pick(m: Map<string, Entry[]>, cat: string, n: number): string[] {
  const list = m.get(cat) ?? [];
  return Array.from({ length: n }, () => {
    const e = list[Math.floor(Math.random() * list.length)];
    if (!e) throw new Error(`empty category ${cat}`);
    return e[1];
  });
}

interface Read {
  path: string;
  status: number;
  bytes: number;
  ms: number;
}
async function read(env: Env, path: string, headers?: HeadersInit): Promise<Read> {
  const t = Date.now();
  const res = await env.ASSETS.fetch(new Request(ORIGIN + path, headers ? { headers } : {}));
  const buf = await res.arrayBuffer();
  return { path, status: res.status, bytes: buf.byteLength, ms: Date.now() - t };
}

async function wave(env: Env, paths: string[]) {
  const t = Date.now();
  const reads = await Promise.all(paths.map((p) => read(env, p)));
  const ms = reads.map((r) => r.ms).sort((a, b) => a - b);
  return {
    n: reads.length,
    wallMs: Date.now() - t,
    maxReadMs: ms.at(-1) ?? 0,
    medianReadMs: ms[Math.floor(ms.length / 2)] ?? 0,
    bytes: reads.reduce((a, r) => a + r.bytes, 0),
    non200: reads.filter((r) => r.status !== 200).length,
  };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body, null, 1), {
    status,
    headers: { "content-type": "application/json" },
  });

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    const q = (k: string, d: number) => Number(url.searchParams.get(k) ?? d);
    try {
      const t0 = Date.now();
      const m = await getManifest(env);
      const manifestMs = Date.now() - t0;

      switch (url.pathname) {
        // A search-shaped read pattern: 3 dependent waves, ~44 reads (docs/06 §9).
        case "/spike/search": {
          const w1 = await wave(env, [
            ...pick(m, "lexroot", 1),
            ...pick(m, "proj", 1),
            ...pick(m, "centroids", 1),
            ...pick(m, "ltr", 1),
            ...pick(m, "dict", 9),
          ]);
          const w2 = await wave(env, [
            ...pick(m, "post", 9),
            ...pick(m, "long", 2),
            ...pick(m, "cluster", 14),
          ]);
          const w3 = await wave(env, [
            ...pick(m, "docs", 4),
            ...pick(m, "cols", 3),
            ...pick(m, "graph", 2),
          ]);
          return json({ manifestMs, totalMs: Date.now() - t0, waves: [w1, w2, w3] });
        }
        // ---- Spike 02b: format v2 (ADR-025) ----
        // Baseline: an invocation that reads nothing.
        case "/spike/v2/noop":
          return json({ ok: true });
        // Warm search: wave A = 9 hashed packs + 8 clusters; wave B = `tails` long-list tails.
        case "/spike/v2/search": {
          const a = await wave(env, [...pick(m, "pack", 9), ...pick(m, "cluster", 8)]);
          const nTails = q("tails", 2);
          const b = nTails > 0 ? await wave(env, pick(m, "tail", nTails)) : null;
          return json({ totalMs: Date.now() - t0, waves: [a, b] });
        }
        // Cold isolate: load the hot set (proj, centroids, ltr, `feat` feature chunks) then search.
        case "/spike/v2/cold": {
          const hot = await wave(env, [
            ...pick(m, "proj", 1),
            ...pick(m, "centroids", 1),
            ...pick(m, "ltr", 1),
            ...pick(m, "feat", q("feat", 4)),
          ]);
          const a = await wave(env, [...pick(m, "pack", 9), ...pick(m, "cluster", 8)]);
          const b = await wave(env, pick(m, "tail", 2));
          return json({ totalMs: Date.now() - t0, waves: [hot, a, b] });
        }
        // Subrequest ceiling: n parallel reads of small files.
        case "/spike/many": {
          return json({ manifestMs, ...(await wave(env, pick(m, "suggest", q("n", 60)))) });
        }
        // Range support on the ASSETS binding.
        case "/spike/range": {
          const path = pick(m, "docs", 1)[0] as string;
          const t = Date.now();
          const res = await env.ASSETS.fetch(
            new Request(ORIGIN + path, { headers: { range: "bytes=1000-1999" } }),
          );
          const body = await res.arrayBuffer();
          return json({
            path,
            status: res.status,
            contentRange: res.headers.get("content-range"),
            acceptRanges: res.headers.get("accept-ranges"),
            bytes: body.byteLength,
            ms: Date.now() - t,
            headers: Object.fromEntries(res.headers),
          });
        }
        // Repeat reads of one file: does a second read get faster (edge/isolate caching)?
        case "/spike/same": {
          const path =
            url.searchParams.get("path") ??
            (pick(m, url.searchParams.get("cat") ?? "post", 1)[0] as string);
          const runs: number[] = [];
          for (let i = 0; i < q("k", 5); i++) runs.push((await read(env, path)).ms);
          return json({ path, runs });
        }
        default:
          return json({ error: "unknown spike route" }, 404);
      }
    } catch (e) {
      console.error(e);
      return json({ error: "internal error, see the Worker's log" }, 500);
    }
  },
} satisfies ExportedHandler<Env>;
