/**
 * Model calls for the evaluations (ADR-058, ADR-059): through the local proxy (tools/ai-proxy),
 * with a neuron cap per UTC day that every evaluation shares, and every answer kept on disk.
 */
import { appendFileSync, existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { CallModel, Entry, Store } from "./deep-cache.js";

/** The day's allowance is spent: stop here and go on tomorrow. */
export class OutOfNeurons extends Error {
  override name = "OutOfNeurons";
}

/** The rows of a JSONL file; a line cut off by a crash is dropped. */
export function rows<T>(path: string): T[] {
  if (!existsSync(path)) return [];
  return readFileSync(path, "utf8")
    .split("\n")
    .filter((l) => l.endsWith("}"))
    .map((l) => JSON.parse(l) as T);
}

export function append(path: string, items: readonly unknown[]): void {
  if (items.length > 0) appendFileSync(path, items.map((x) => `${JSON.stringify(x)}\n`).join(""));
}

export interface AiOptions {
  /** Holds `neurons.jsonl`, shared by every evaluation, and `{name}.answers.jsonl`. */
  readonly dir: string;
  readonly name: string;
  readonly url: string;
  readonly cap: number;
}

export function openAi({ dir, name, url, cap }: AiOptions) {
  const ledger = join(dir, "neurons.jsonl");
  const cache = join(dir, `${name}.answers.jsonl`);
  const day = new Date().toISOString().slice(0, 10);
  let spent = rows<{ day: string; neurons: number }>(ledger)
    .filter((r) => r.day === day)
    .reduce((a, r) => a + r.neurons, 0);
  let repeated = 0;
  const answers = new Map(rows<Entry>(cache).map((e) => [e.key, e]));

  const call: CallModel = async (model, input) => {
    for (let attempt = 1; ; attempt++) {
      if (spent >= cap) throw new OutOfNeurons();
      let error: unknown;
      try {
        const res = await fetch(url, {
          method: "POST",
          body: JSON.stringify({ model, input }),
          signal: AbortSignal.timeout(40_000),
        });
        const body = (await res.json()) as { out?: unknown; error?: string };
        if (body.out !== undefined) return body.out;
        error = body.error;
      } catch (e) {
        error = e;
      }
      if (attempt === 4) throw new Error(`${model}: ${String(error)}`);
      repeated++;
      await new Promise((r) => setTimeout(r, 1500 * attempt));
    }
  };
  const store: Store = {
    get: (k) => answers.get(k),
    add: (entries) => {
      append(cache, entries);
      for (const e of entries) answers.set(e.key, e);
      const neurons = entries.reduce((a, e) => a + e.neurons, 0);
      spent += neurons;
      append(ledger, [{ day, neurons, name }]);
    },
  };
  return { call, store, spent: () => spent, repeated: () => repeated };
}
