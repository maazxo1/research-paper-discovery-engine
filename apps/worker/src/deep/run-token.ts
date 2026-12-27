/**
 * The token of one Deep Search run (doc 16 §4). `plan` issues it; `grade` and `explain` need
 * it. It carries the question, so later steps cannot be used for another one, and BudgetDO
 * counts the steps taken under its id.
 */
import { newNonce, open, seal } from "../http/signed-token.js";

export const RUN_TTL_S = 600;

export interface RunClaims {
  readonly id: string;
  readonly q: string;
  /** Expiry, Unix seconds. */
  readonly exp: number;
}

export function newRun(q: string, nowS: number = Math.floor(Date.now() / 1000)): RunClaims {
  return { id: newNonce(), q, exp: nowS + RUN_TTL_S };
}

export const signRun = (key: CryptoKey, run: RunClaims): Promise<string> => seal(key, "deep1", run);

export type RunResult =
  | { readonly ok: true; readonly run: RunClaims }
  | { readonly ok: false; readonly reason: "malformed" | "signature" | "expired" };

export async function verifyRun(
  key: CryptoKey,
  token: string,
  nowS: number = Math.floor(Date.now() / 1000),
): Promise<RunResult> {
  const r = await open(key, "deep1", token);
  if (!r.ok) return r;
  const c = (r.payload ?? {}) as Partial<RunClaims>;
  if (typeof c.id !== "string" || typeof c.q !== "string" || !Number.isInteger(c.exp)) {
    return { ok: false, reason: "malformed" };
  }
  if ((c.exp as number) < nowS) return { ok: false, reason: "expired" };
  return { ok: true, run: c as RunClaims };
}
