/** What every Workers AI call needs: a time limit, and the cost the response reports. */

/** The promise's value, or "timeout" after `ms`. The call itself keeps running. */
export function withTimeout<T>(p: Promise<T>, ms: number): Promise<T | "timeout"> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const t = new Promise<"timeout">((resolve) => {
    timer = setTimeout(() => resolve("timeout"), ms);
  });
  return Promise.race([p, t]).finally(() => clearTimeout(timer));
}

/** The cost a Workers AI response reports (spike 04: `meta.neurons` or `usage.neurons`). */
export function reportedNeurons(out: unknown): number | null {
  const o = out as { meta?: { neurons?: unknown }; usage?: { neurons?: unknown } } | null;
  const n = o?.meta?.neurons ?? o?.usage?.neurons;
  return typeof n === "number" && Number.isFinite(n) && n >= 0 ? n : null;
}
