/**
 * Splits a stream of concatenated JSON objects (`wrangler tail --format json` prints one
 * pretty-printed object per event) into parsed objects, keeping any incomplete tail.
 */
export function splitJsonObjects(buffer: string): { objects: unknown[]; rest: string } {
  const objects: unknown[] = [];
  let depth = 0;
  let inString = false;
  let escaped = false;
  let start = -1;
  for (let i = 0; i < buffer.length; i++) {
    const c = buffer[i];
    if (inString) {
      if (escaped) escaped = false;
      else if (c === "\\") escaped = true;
      else if (c === '"') inString = false;
      continue;
    }
    if (c === '"') inString = true;
    else if (c === "{") {
      if (depth === 0) start = i;
      depth++;
    } else if (c === "}" && depth > 0) {
      depth--;
      if (depth === 0 && start >= 0) {
        const text = buffer.slice(start, i + 1);
        try {
          objects.push(JSON.parse(text));
        } catch {
          // Not JSON after all (a log line with braces): skip it.
        }
        start = -1;
      }
    }
  }
  // Only an object still open at the end is worth keeping; text between objects is not JSON.
  return { objects, rest: depth > 0 && start >= 0 ? buffer.slice(start) : "" };
}

export interface Dist {
  readonly n: number;
  readonly p50: number;
  readonly p90: number;
  readonly p99: number;
  readonly max: number;
}

export function dist(xs: readonly number[]): Dist {
  const s = [...xs].sort((a, b) => a - b);
  const q = (p: number): number =>
    s.length === 0 ? Number.NaN : (s[Math.floor(p * (s.length - 1))] as number);
  return { n: s.length, p50: q(0.5), p90: q(0.9), p99: q(0.99), max: q(1) };
}
