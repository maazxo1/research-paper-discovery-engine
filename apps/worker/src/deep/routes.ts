/**
 * Deep Search's model calls (doc 16, ADR-043): `POST /v1/deep/plan`, `/grade` and `/explain`.
 * The browser runs the search itself; these three only call Workers AI, under a signed run
 * token and BudgetDO's limits.
 *
 * A model that fails, is slow or answers nonsense gives a 200 with a `degraded` entry: the
 * browser carries on with what it has. Only refused requests (limits, budget, a bad or ended
 * run) are errors.
 */
import type { Hono } from "hono";
import * as z from "zod/mini";
import { reportedNeurons, withTimeout } from "../ai/call.js";
import { DEEP_MODELS, isRetired, logModelFailure } from "../ai/models.js";
import { budget, type DeepStep } from "../budget.js";
import { readJson } from "../http/body.js";
import { clientSubject } from "../http/client.js";
import { ProblemError, rateLimited } from "../http/problem.js";
import { hmacKey, MAX_TOKEN_CHARS } from "../http/signed-token.js";
import type { Ctx } from "../search/common.js";
import {
  answerJson,
  explainTask,
  gradeInput,
  parseGrades,
  parsePlan,
  parseReasons,
  planTask,
  type WriteTask,
} from "./prompts.js";
import { newRun, type RunClaims, signRun, verifyRun } from "./run-token.js";

export const RUNS_PER_DAY = 3;
/** Neurons reserved by a round's `plan`: spike 09's costs with some headroom (doc 16 §5). */
export const ROUND_NEURONS = { first: 125, second: 100 } as const;
export const WRITE_TIMEOUT_MS = 8000;
export const GRADE_TIMEOUT_MS = 5000;
export const MAX_PAPERS = 10;
const MAX_BODY_CHARS = 32 * 1024;
/** clef-flash costs 3,455 neurons per million input tokens; its answer reports the tokens. */
const GRADE_NEURONS_PER_TOKEN = 3455 / 1e6;
/** Charged when a writing call times out: it may still run and be billed. */
const WRITE_ESTIMATE = { plan: 3, explain: 25 } as const;

const token = z.string().check(z.maxLength(MAX_TOKEN_CHARS));
const papers = z
  .array(
    z.strictObject({
      title: z.string().check(z.maxLength(300)),
      abstract: z.string().check(z.maxLength(1500)),
    }),
  )
  .check(z.minLength(1), z.maxLength(MAX_PAPERS));
const PlanBody = z.union([
  z.strictObject({ question: z.string().check(z.trim(), z.minLength(10), z.maxLength(500)) }),
  z.strictObject({
    run_token: token,
    titles: z
      .array(z.string().check(z.maxLength(300)))
      .check(z.minLength(1), z.maxLength(MAX_PAPERS)),
  }),
]);
const PapersBody = z.strictObject({ run_token: token, papers });

/** Deep Search is on: the setting, and the key its tokens are signed with. */
export function deepEnabled(env: Env): boolean {
  return env.DEEP_ENABLED === "1" && (env.RERANK_KEY ?? "") !== "";
}

/** The signing key; 404 while Deep Search is switched off. */
function openKey(c: Ctx): Promise<CryptoKey> {
  c.header("cache-control", "private, no-store");
  if (!deepEnabled(c.env)) throw new ProblemError("not-found");
  return hmacKey(c.env.RERANK_KEY as string);
}

async function runOf(key: CryptoKey, runToken: string): Promise<RunClaims> {
  const r = await verifyRun(key, runToken);
  if (r.ok) return r.run;
  if (r.reason === "expired") throw new ProblemError("deep-run-ended", "the run has expired");
  throw new ProblemError("validation-error", "run_token: invalid");
}

/** Counts the step against the run (and, for a first plan, the visitor and the day). */
async function admit(
  c: Ctx,
  run: RunClaims,
  step: DeepStep,
  neurons = 0,
  first = false,
): Promise<void> {
  const r = await budget(c.env).admitDeep({
    run: run.id,
    step,
    expS: run.exp,
    neurons,
    ...(first
      ? {
          start: {
            subject: `deep:${clientSubject(c.req.header("cf-connecting-ip"))}`,
            perDay: RUNS_PER_DAY,
          },
        }
      : {}),
  });
  switch (r.status) {
    case "ok":
      return;
    case "rate-limited":
      throw rateLimited(`at most ${RUNS_PER_DAY} deep searches a day`, r.resetS);
    case "budget":
      throw new ProblemError("budget-exhausted", "today's free Deep Search allowance is used up");
    case "run-limit":
      throw new ProblemError("deep-run-ended", `the run has used all its ${step} steps`);
    case "expired":
      throw new ProblemError("deep-run-ended", "the run has expired");
  }
}

function spend(c: Ctx, run: RunClaims, neurons: number): void {
  c.executionCtx.waitUntil(budget(c.env).spendDeep(run.id, neurons));
}

/**
 * Runs a writing task; null when no usable JSON came back. A retired model is skipped for the
 * next one; any other failure is not retried, since a second slow call helps nobody.
 */
async function write(
  c: Ctx,
  run: RunClaims,
  step: keyof typeof WRITE_ESTIMATE,
  task: WriteTask,
): Promise<unknown> {
  for (const model of DEEP_MODELS.write) {
    try {
      const out: unknown = await withTimeout(
        c.env.AI.run(
          model as never,
          {
            messages: [
              { role: "system", content: task.system },
              { role: "user", content: task.user },
            ],
            max_tokens: task.maxTokens,
            temperature: 0,
            response_format: { type: "json_schema", json_schema: task.schema },
            chat_template_kwargs: { enable_thinking: false },
          } as never,
        ) as Promise<unknown>,
        WRITE_TIMEOUT_MS,
      );
      spend(
        c,
        run,
        out === "timeout" ? WRITE_ESTIMATE[step] : (reportedNeurons(out) ?? WRITE_ESTIMATE[step]),
      );
      return out === "timeout" ? null : answerJson(out);
    } catch (e) {
      logModelFailure(model, e, c.get("requestId"));
      if (!isRetired(e)) return null;
    }
  }
  return null;
}

/** Sub-searches for a question; with a run token, more of them for a second round. */
async function plan(c: Ctx): Promise<Response> {
  const key = await openKey(c);
  const body = await readJson(c.req, PlanBody, MAX_BODY_CHARS);
  const first = "question" in body;
  const run = first ? newRun(body.question) : await runOf(key, body.run_token);
  await admit(c, run, "plan", first ? ROUND_NEURONS.first : ROUND_NEURONS.second, first);
  const [runToken, answer] = await Promise.all([
    first ? signRun(key, run) : body.run_token,
    write(c, run, "plan", planTask(run.q, first ? [] : body.titles)),
  ]);
  const queries = parsePlan(answer, run.q);
  return c.json({
    run_token: runToken,
    queries,
    degraded: queries.length === 0 ? ["plan"] : [],
  });
}

/** A relevance score from 0 to 3 for each of up to ten papers, in input order. */
async function grade(c: Ctx): Promise<Response> {
  const key = await openKey(c);
  const body = await readJson(c.req, PapersBody, MAX_BODY_CHARS);
  const run = await runOf(key, body.run_token);
  await admit(c, run, "grade");
  const input = gradeInput(run.q, body.papers);
  // ~4 characters a token; only used when the answer does not report its size.
  const estimate = (JSON.stringify(input).length / 4) * GRADE_NEURONS_PER_TOKEN;
  let scores: number[] | null = null;
  try {
    const out: unknown = await withTimeout(
      c.env.AI.run(DEEP_MODELS.grade as never, input as never) as Promise<unknown>,
      GRADE_TIMEOUT_MS,
    );
    const tokens = (out as { usage?: { input_tokens?: unknown } } | null)?.usage?.input_tokens;
    spend(c, run, typeof tokens === "number" ? tokens * GRADE_NEURONS_PER_TOKEN : estimate);
    if (out !== "timeout") scores = parseGrades(out, body.papers.length);
  } catch (e) {
    logModelFailure(DEEP_MODELS.grade, e, c.get("requestId"));
  }
  return c.json({ scores, degraded: scores === null ? ["grade"] : [] });
}

/** One short reason per paper, in input order (null where there is none). */
async function explain(c: Ctx): Promise<Response> {
  const key = await openKey(c);
  const body = await readJson(c.req, PapersBody, MAX_BODY_CHARS);
  const run = await runOf(key, body.run_token);
  await admit(c, run, "explain");
  const answer = await write(c, run, "explain", explainTask(run.q, body.papers));
  const reasons = parseReasons(answer, body.papers.length);
  return c.json({ reasons, degraded: reasons.every((r) => r === null) ? ["explain"] : [] });
}

export function deepRoutes(app: Hono<{ Bindings: Env; Variables: { requestId: string } }>): void {
  app.post("/v1/deep/plan", plan);
  app.post("/v1/deep/grade", grade);
  app.post("/v1/deep/explain", explain);
}
