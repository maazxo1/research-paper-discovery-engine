/**
 * The cron entry (ADR-040): every run does one small step, because a scheduled Worker on the
 * free plan has 10 ms of CPU. Runs alternate between harvesting and embedding; a run whose
 * turn has nothing to do gives it to the other.
 *
 * `INGEST_PAUSED` / `EMBED_PAUSED` = "1" stop either half (doc 09 runbook).
 */
import { budget } from "../budget.js";
import { EMBED_MODEL, embedderMatches } from "../embedder.js";
import { type IndexState, tryGetIndex } from "../index-state.js";
import type { Fetcher } from "./arxiv.js";
import { embedStep } from "./embed-step.js";
import { harvestStep } from "./harvest.js";

/** Matches the cron expression in wrangler.jsonc. */
export const CRON_MINUTES = 2;

export interface TickDeps {
  readonly fetch: Fetcher;
  readonly runModel: (documents: string[]) => Promise<unknown>;
}

const prodDeps = (env: Env): TickDeps => ({
  fetch: (url, init) => fetch(url, init),
  runModel: (documents) => env.AI.run(EMBED_MODEL, { documents }),
});

export async function tick(
  env: Env,
  now: number,
  deps: TickDeps = prodDeps(env),
): Promise<Record<string, unknown>> {
  const index = await tryGetIndex(env);
  if (index === null) return { did: "idle", reason: "no index" };
  const harvest = async (i: IndexState) =>
    env.INGEST_PAUSED === "1"
      ? ({ did: "idle" } as const)
      : harvestStep({ db: env.DB, index: i, fetch: deps.fetch, now });
  const embed = async (i: IndexState) =>
    // Vectors of another model would not be comparable with the index (ADR-030).
    env.EMBED_PAUSED === "1" || !embedderMatches(i.handle.manifest.vector)
      ? ({ did: "idle" } as const)
      : embedStep({ db: env.DB, budget: budget(env), run: deps.runModel });
  const harvestFirst = Math.floor(now / (CRON_MINUTES * 60_000)) % 2 === 0;
  for (const [step, run] of harvestFirst
    ? ([
        ["harvest", harvest],
        ["embed", embed],
      ] as const)
    : ([
        ["embed", embed],
        ["harvest", harvest],
      ] as const)) {
    const r = await run(index);
    if (r.did !== "idle" && r.did !== "budget") return { step, ...r };
  }
  return { did: "idle" };
}

export async function scheduled(c: ScheduledController, env: Env): Promise<void> {
  try {
    const r = await tick(env, c.scheduledTime);
    if (r.did !== "idle") {
      const level = r.did === "failed" ? "warn" : "info";
      console.log(JSON.stringify({ level, msg: "ingest", ...r }));
    }
  } catch (e) {
    console.error(JSON.stringify({ level: "error", msg: "ingest failed", error: String(e) }));
    throw e; // recorded as a failed cron event; the next run repeats the step
  }
}
