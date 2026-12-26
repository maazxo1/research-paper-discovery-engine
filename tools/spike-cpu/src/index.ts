/**
 * Throwaway diagnosis Worker (Phase 2 exit check): runs one stage of the served search path
 * per request over the deployed sample index, so `wrangler tail` reports Cloudflare's own
 * `cpuTime` for that stage. Workers clocks do not advance during CPU work, so in-code timers
 * cannot measure this.
 *
 *   GET  /d/noop                     baseline (routing + response)
 *   GET  /d/open                     fresh openIndex + centroids (a cold isolate's stage 1)
 *   GET  /d/feat?n=2                 fetch and open n feature chunks
 *   POST /d/stage?upto=…  {q, vec}   on the isolate's warm index:
 *        plan    parse only
 *        reads   fetch the search's pack + cluster files (arrayBuffer), no scoring
 *        lex     full lexical engine
 *        dense   full dense engine (vector supplied by the client: no Workers AI call)
 *        both    lexical ∥ dense, as the route runs them
 *
 * Every response logs one JSON line `{id, stage, cold}`; the probe matches tail events by it.
 */
import {
  BudgetedSource,
  fetchSource,
  HotSet,
  type IndexHandle,
  openIndex,
  SEARCH_READ_LIMITS,
} from "@rpde/index-access";
import { CoreFeatures, paths } from "@rpde/index-format";
import { plan as makePlan } from "@rpde/query-parser";
import {
  AccumulatorPool,
  chooseProbes,
  DEFAULT_MAX_CLUSTER_BYTES,
  packPaths,
  searchDense,
  searchLexical,
} from "@rpde/search";

interface Env {
  ASSETS: Fetcher;
}

const WAVE_A_READS = 20;
const accumulators = new AccumulatorPool();
let warm: Promise<{ handle: IndexHandle; hot: HotSet }> | null = null;

function source(env: Env) {
  return fetchSource({ fetch: (url) => env.ASSETS.fetch(url) }, "https://assets.local");
}

async function openWarm(env: Env): Promise<{ handle: IndexHandle; hot: HotSet }> {
  const src = source(env);
  const handle = await openIndex(src);
  const hot = new HotSet(handle, src);
  await hot.prepare();
  return { handle, hot };
}

function decodeVec(b64: string): Float32Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    const id = url.searchParams.get("id") ?? "";
    const stage = url.pathname.slice(3);
    let cold = false;
    const done = (body: unknown): Response => {
      console.log(JSON.stringify({ id, stage: url.searchParams.get("upto") ?? stage, cold }));
      return Response.json(body);
    };

    if (stage === "noop") return done({ ok: true });
    if (stage === "open") {
      const { handle } = await openWarm(env);
      return done({ v: handle.v });
    }
    if (stage === "feat") {
      const n = Number(url.searchParams.get("n") ?? "2");
      const src = source(env);
      let docs = 0;
      for (let i = 0; i < n; i++) {
        const bytes = await src.get(paths.featureCore(1));
        if (bytes !== null) docs += new CoreFeatures(bytes, []).count;
      }
      return done({ docs });
    }
    if (stage !== "stage" || req.method !== "POST")
      return new Response("not found", { status: 404 });

    if (warm === null) {
      cold = true;
      warm = openWarm(env);
    }
    const { handle, hot } = await warm;
    const { q, vec } = (await req.json()) as { q: string; vec: string };
    const upto = url.searchParams.get("upto") ?? "plan";
    const plan = makePlan(q);
    if (upto === "plan") return done({ terms: plan.lexTerms.length });

    const src = new BudgetedSource(source(env), SEARCH_READ_LIMITS);
    const v = decodeVec(vec);
    const terms = plan.lexTerms.map((t) => t.term);
    const packs = terms.length === 0 ? [] : packPaths(handle, terms);
    const maxReads = Math.max(0, WAVE_A_READS - packs.length);

    if (upto === "reads") {
      const probes = chooseProbes(hot.centroids, v, {
        minProbes: handle.manifest.vector.nprobe_default,
        maxProbes: handle.manifest.vector.nprobe_max,
        maxReads,
        maxBytes: DEFAULT_MAX_CLUSTER_BYTES,
      });
      const all = [...packs, ...probes.clusters.map((c) => paths.cluster(handle.v, c))];
      await Promise.all(all.map((p) => src.get(p)));
      return done({ reads: src.reads, bytes: src.bytes });
    }

    const lex = async () => {
      if (plan.lexTerms.length === 0) return 0;
      const acc = accumulators.acquire();
      try {
        return (await searchLexical(src, handle, plan.lexTerms, { accumulator: acc })).ids.length;
      } finally {
        accumulators.release(acc);
      }
    };
    const dense = async () =>
      (await searchDense(src, handle, hot.centroids, v, { maxReads })).ids.length;
    if (upto === "lex") return done({ n: await lex(), reads: src.reads, bytes: src.bytes });
    if (upto === "dense") return done({ n: await dense(), reads: src.reads, bytes: src.bytes });
    const [a, b] = await Promise.all([lex(), dense()]);
    return done({ n: a + b, reads: src.reads, bytes: src.bytes });
  },
} satisfies ExportedHandler<Env>;
