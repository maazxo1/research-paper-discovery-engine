/**
 * The query mix the Cloudflare probes replay: LitSearch questions plus a three-word keyword
 * version of each, so both long natural-language and short keyword searches are measured.
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";

export interface ProbeQuery {
  readonly kind: "question" | "keyword";
  readonly q: string;
}

/** Keyword-style queries: the three longest distinct words of a question. */
export function keywordQuery(text: string): string {
  const words = [...new Set(text.toLowerCase().match(/[a-z][a-z-]{3,}/g) ?? [])];
  return words
    .sort((a, b) => b.length - a.length || (a < b ? -1 : 1))
    .slice(0, 3)
    .join(" ");
}

/** `n` searches from `<sampleDir>/eval/queries.jsonl`: n/2 questions and their keyword forms. */
export async function loadProbeQueries(sampleDir: string, n: number): Promise<ProbeQuery[]> {
  const questions = (await readFile(join(sampleDir, "eval/queries.jsonl"), "utf8"))
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l) => (JSON.parse(l) as { query: string }).query)
    .slice(0, Math.ceil(n / 2));
  return questions.flatMap((q) => [
    { kind: "question" as const, q },
    { kind: "keyword" as const, q: keywordQuery(q) },
  ]);
}
