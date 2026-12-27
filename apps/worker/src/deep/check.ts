/**
 * Ask mode's checker (doc 16 §7, ADR-059): does an abstract support a sentence that cites it?
 * One call per abstract, with every sentence citing it. Used by the Worker and, unchanged, by
 * the test on expert-labelled claims (`check:eval`).
 */
import { data, type PaperText } from "./prompts.js";

/** Longer than the grader reads: results often stand at the end of an abstract. */
export const MAX_CHECK_CHARS = 3000;

/** What the abstract does to the statement; the score is the probability of "supports". */
const VERDICTS = {
  supports: "The abstract states this or directly shows that it is true",
  contradicts: "The abstract states or shows the opposite, or a different result",
  silent: "The abstract does not say enough to tell, or only covers the same topic",
};

/** Two ways of asking, compared on the tuning claims (ADR-059). */
export type CheckForm = "choice" | "yes-no";

export function checkInput(paper: PaperText, sentences: readonly string[], form: CheckForm) {
  return {
    model: "clef-flash",
    state: `Abstract of a paper:\n<paper>\n${data(`${paper.title}\n${paper.abstract}`).slice(0, MAX_CHECK_CHARS)}\n</paper>`,
    questions: Object.fromEntries(
      sentences.map((s, i) => [
        `s${i + 1}`,
        form === "choice"
          ? {
              type: "choice",
              instructions: `Statement: "${data(s)}" What does the abstract say about this statement?`,
              criteria: VERDICTS,
            }
          : {
              type: "noul",
              instructions: `Statement: "${data(s)}" Does the abstract state this statement or directly show that it is true? Answer no if it only covers the same topic, or if any detail differs.`,
            },
      ]),
    ),
  };
}

/** The probability that the abstract supports each sentence, or null if any is missing. */
export function parseCheck(out: unknown, n: number, form: CheckForm): number[] | null {
  type Answer = { noul?: unknown; probabilities?: { supports?: unknown } };
  const answers = (out as { answers?: Record<string, Answer> } | null)?.answers;
  const scores: number[] = [];
  for (let i = 1; i <= n; i++) {
    const a = answers?.[`s${i}`];
    const p = form === "choice" ? a?.probabilities?.supports : a?.noul;
    if (typeof p !== "number" || !(p >= 0 && p <= 1)) return null;
    scores.push(p);
  }
  return scores;
}
