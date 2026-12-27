/**
 * Scores Ask mode's checker on SciFact claims (ADR-059): one row per claim and cited abstract,
 * with the probability that the abstract supports the claim.
 *
 *   pnpm --filter @rpde/web check:eval --pairs ../../out/full/deep/scifact-tune.jsonl \
 *     --out ../../out/full/deep --name scifact-tune --forms choice,yes-no
 *
 * `rpde full deep checker` makes the pairs and reads the scores.
 */
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { type CheckForm, checkInput, parseCheck } from "../../worker/src/deep/check.js";
import { append, OutOfNeurons, openAi, rows } from "./ai-budget.js";

const CLEF = "@cf/cloudflare/clef-flash";

const { values } = parseArgs({
  options: {
    ai: { type: "string", default: "http://127.0.0.1:8812" },
    pairs: { type: "string" },
    out: { type: "string" },
    name: { type: "string" },
    forms: { type: "string" },
    cap: { type: "string", default: "4500" },
  },
});
if (!values.pairs || !values.out || !values.name || !values.forms) {
  throw new Error("check:eval needs --pairs, --out, --name and --forms");
}
interface Pair {
  readonly id: string;
  readonly claim: string;
  readonly title: string;
  readonly abstract: string;
}
const out = resolve(values.out);
const pairs = rows<Pair>(resolve(values.pairs));
const ai = openAi({ dir: out, name: values.name, url: values.ai, cap: Number(values.cap) });
const SCORES = join(out, `${values.name}.scores.jsonl`);
const done = new Set(rows<{ id: string; form: string }>(SCORES).map((r) => `${r.id} ${r.form}`));
const queue = (values.forms.split(",") as CheckForm[]).flatMap((form) =>
  pairs.filter((p) => !done.has(`${p.id} ${form}`)).map((p) => ({ p, form })),
);

let failed = 0;
async function worker(): Promise<void> {
  for (let x = queue.shift(); x !== undefined; x = queue.shift()) {
    const { p, form } = x;
    try {
      const answer = await ai.call(CLEF, checkInput(p, [p.claim], form));
      const score = parseCheck(answer, 1, form)?.[0];
      if (score === undefined) throw new Error("no score in the answer");
      const tokens = (answer as { usage?: { input_tokens?: number } }).usage?.input_tokens ?? 0;
      const neurons = (tokens * 3455) / 1e6;
      ai.store.add([{ key: `${form}:${p.id}`, value: score, neurons }]);
      append(SCORES, [{ id: p.id, form, score, neurons }]);
    } catch (e) {
      if (e instanceof OutOfNeurons) {
        console.log("stopped at the day's allowance");
        queue.length = 0;
        return;
      }
      failed++;
      console.error(`${p.id} ${form}: ${String(e)}`);
    }
  }
}
await Promise.all(Array.from({ length: 6 }, worker));
console.log(`${ai.spent().toFixed(0)} neurons today, ${failed} failed`);
if (failed > 0) process.exitCode = 1;
