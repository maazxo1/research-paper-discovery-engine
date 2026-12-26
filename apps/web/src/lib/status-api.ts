/** The operator's status (`GET /v1/admin/status`, doc 07 §6). */
export interface SiteStatus {
  readonly now: string;
  readonly index: {
    readonly version: number;
    readonly papers: number;
    readonly built_at: string;
  } | null;
  readonly budgets: Readonly<Record<string, { readonly used: number; readonly cap: number }>>;
  readonly new_papers: { readonly waiting: number; readonly searchable_by_meaning: number };
  readonly harvest: {
    readonly paused: boolean;
    readonly embedding_paused: boolean;
    readonly collected_to: string | null;
    readonly last_step_at: string | null;
    readonly sweep: {
      readonly from: string;
      readonly to: string;
      readonly position: number;
      readonly failures: number;
    } | null;
  };
  readonly last_merge: { readonly index_version: number; readonly at: string } | null;
}

/** The token was refused: ask for it again. */
export class StatusTokenError extends Error {
  override name = "StatusTokenError";
}

export async function fetchStatus(token: string, signal?: AbortSignal): Promise<SiteStatus> {
  const res = await fetch("/v1/admin/status", {
    headers: { authorization: `Bearer ${token}` },
    ...(signal ? { signal } : {}),
  });
  if (res.ok) return (await res.json()) as SiteStatus;
  if (res.status === 401) throw new StatusTokenError("That token was not accepted.");
  if (res.status === 404) throw new Error("The status page is not switched on for this site.");
  throw new Error(`The status could not be read (error ${res.status}).`);
}

const HOUR = 3_600_000;
/** The collection runs once a day; a day and a half without progress means it is stuck. */
export const LATE_AFTER_MS = 36 * HOUR;

export interface HarvestState {
  readonly ok: boolean;
  readonly text: string;
}

/** What the daily collection is doing, in one sentence. */
export function harvestState(s: SiteStatus): HarvestState {
  const h = s.harvest;
  if (h.paused) return { ok: false, text: "Paused by a setting." };
  if (h.collected_to === null) return { ok: false, text: "Has not run yet." };
  const now = Date.parse(s.now);
  if (h.sweep !== null) {
    // A first run, or one after a long pause, works through several weeks: its last step is
    // recent even though the date it has reached is old.
    const stalled = now - Date.parse(h.last_step_at ?? "") > 2 * HOUR;
    if (stalled) return { ok: false, text: "Stopped in the middle of a collection." };
    return h.sweep.failures > 0
      ? { ok: false, text: `Retrying: arXiv refused the last ${h.sweep.failures} request(s).` }
      : { ok: true, text: `Collecting now, ${h.sweep.position} papers read so far.` };
  }
  return now - Date.parse(h.collected_to) > LATE_AFTER_MS
    ? { ok: false, text: "Late: nothing collected for more than a day and a half." }
    : { ok: true, text: "Up to date." };
}
