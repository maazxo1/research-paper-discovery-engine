/**
 * Query-term highlighting in the browser. The Worker returns the query's analysed terms
 * (stems such as `retriev`); running the same analyzer (@rpde/tokenizer) over a title or
 * snippet gives each word's term and its offsets, so `retrieval`, `Retrieving` and
 * `retrieved` all light up for one query word, exactly as the index matched them.
 */
import { analyze } from "@rpde/tokenizer";

export interface Segment {
  readonly text: string;
  readonly hit: boolean;
}

export function highlight(text: string, terms: ReadonlySet<string>): Segment[] {
  const s = text.normalize("NFC"); // the analyzer's offsets are into the NFC form
  if (terms.size === 0 || s.length === 0) return s.length === 0 ? [] : [{ text: s, hit: false }];
  // A compound and its parts (`U-Net` → `unet`, `u`, `net`) overlap: sort, then merge.
  const hits = analyze(s)
    .filter((t) => t.kind !== "bigram" && terms.has(t.term))
    .map((t): [number, number] => [t.start, t.end])
    .sort((x, y) => x[0] - y[0] || y[1] - x[1]);
  const ranges: [number, number][] = [];
  for (const [a, b] of hits) {
    const last = ranges.at(-1);
    if (last !== undefined && a <= last[1]) last[1] = Math.max(last[1], b);
    else ranges.push([a, b]);
  }
  const out: Segment[] = [];
  let at = 0;
  for (const [a, b] of ranges) {
    if (a > at) out.push({ text: s.slice(at, a), hit: false });
    out.push({ text: s.slice(a, b), hit: true });
    at = b;
  }
  if (at < s.length) out.push({ text: s.slice(at), hit: false });
  return out;
}
