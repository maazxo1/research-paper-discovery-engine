/**
 * Deep Search's model calls for the evaluation (ADR-058): the Worker's own prompts and parsers,
 * with every answer stored under its input, so a second setting pays only for new answers.
 */
import { createHash } from "node:crypto";
import {
  answerJson,
  gradeInput,
  type PaperText,
  parseGrades,
  parsePlan,
  planTask,
} from "../../worker/src/deep/prompts.js";
import type { DeepApi } from "../src/lib/deep-api.js";

const GLM = "@cf/zai-org/glm-4.7-flash";
const CLEF = "@cf/cloudflare/clef-flash";
/** As in the Worker (deep/routes.ts). */
const CLEF_NEURONS_PER_TOKEN = 3455 / 1e6;

export interface Entry {
  readonly key: string;
  readonly value: unknown;
  readonly neurons: number;
}

/** Stored answers; `add` must be durable before it returns. */
export interface Store {
  get(key: string): Entry | undefined;
  add(entries: readonly Entry[]): void;
}

export type CallModel = (model: string, input: unknown) => Promise<unknown>;

const key = (kind: string, ...parts: readonly string[]): string =>
  `${kind}:${createHash("sha256").update(JSON.stringify(parts)).digest("hex").slice(0, 32)}`;

export interface CachedApi {
  readonly api: DeepApi;
  /** Neurons of every answer this run used, stored ones included: what the run would cost. */
  cost(): number;
}

/** One run's API: `question` fixes what the grades are for (the Worker reads it from the token). */
export function cachedDeepApi(question: string, store: Store, call: CallModel): CachedApi {
  const used = new Map<string, number>();
  const use = (e: Entry) => used.set(e.key, e.neurons);

  const plan = async (titles: readonly string[]): Promise<string[]> => {
    const k = key("plan", question, ...titles);
    let e = store.get(k);
    if (e === undefined) {
      const task = planTask(question, titles);
      const out = await call(GLM, {
        messages: [
          { role: "system", content: task.system },
          { role: "user", content: task.user },
        ],
        max_tokens: task.maxTokens,
        temperature: 0,
        response_format: { type: "json_schema", json_schema: task.schema },
        chat_template_kwargs: { enable_thinking: false },
      });
      const value = parsePlan(answerJson(out), question);
      if (value.length === 0) throw new Error("no sub-searches in the answer");
      const neurons = (out as { usage?: { neurons?: unknown } }).usage?.neurons;
      e = { key: k, value, neurons: typeof neurons === "number" ? neurons : 3 };
      store.add([e]);
    }
    use(e);
    return [...(e.value as string[])];
  };

  const grade = async (papers: readonly PaperText[]): Promise<number[]> => {
    const keys = papers.map((p) => key("grade", question, p.title, p.abstract));
    const missing = papers.flatMap((p, i) =>
      store.get(keys[i] as string) === undefined ? [{ p, key: keys[i] as string }] : [],
    );
    if (missing.length > 0) {
      const texts = missing.map((m) => m.p);
      const out = await call(CLEF, gradeInput(question, texts));
      const scores = parseGrades(out, texts.length);
      if (scores === null) throw new Error("no grades in the answer");
      const tokens = (out as { usage?: { input_tokens?: unknown } }).usage?.input_tokens;
      if (typeof tokens !== "number") throw new Error("the grader did not report its size");
      const neurons = (tokens * CLEF_NEURONS_PER_TOKEN) / texts.length;
      store.add(missing.map((m, i) => ({ key: m.key, value: scores[i], neurons })));
    }
    return keys.map((k) => {
      const e = store.get(k) as Entry;
      use(e);
      return e.value as number;
    });
  };

  return {
    api: {
      plan: async () => ({ token: "", queries: await plan([]) }),
      planMore: (_token, titles) => plan(titles.slice(0, 10)),
      grade: (_token, papers) => grade(papers),
      // Reasons do not change the list.
      explain: async (_token, papers) => papers.map(() => "-"),
    },
    cost: () => [...used.values()].reduce((a, b) => a + b, 0),
  };
}
