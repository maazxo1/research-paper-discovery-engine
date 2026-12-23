/**
 * Fielded query syntax (doc 06 §2.1) → AST, and AST → text.
 *
 *   query   := clause*
 *   clause  := ['-'] (field ':' value | '"' phrase '"' | term)
 *   value   := '"' text '"' | non-space run
 *
 * The parser is total: every string parses, nothing throws. Unknown fields (`foo:bar`) and
 * empty values (`author:`) are plain terms; an unclosed quote runs to the end of the input.
 * `parse(print(ast))` equals `ast` for every AST `parse` produces.
 */

export const FIELDS = [
  "author",
  "title",
  "abstract",
  "venue",
  "topic",
  "year",
  "doi",
  "arxiv",
  "oa",
  "type",
  "cites",
  "citedby",
] as const;
export type Field = (typeof FIELDS)[number];
const FIELD_SET: ReadonlySet<string> = new Set(FIELDS);

export type Clause =
  | { readonly kind: "term"; readonly neg: boolean; readonly text: string }
  | { readonly kind: "phrase"; readonly neg: boolean; readonly text: string }
  | {
      readonly kind: "field";
      readonly neg: boolean;
      readonly field: Field;
      readonly value: string;
      /** The value was written in quotes (it may contain spaces). */
      readonly quoted: boolean;
    };

export interface Query {
  readonly clauses: readonly Clause[];
}

const isSpace = (ch: string): boolean => /\s/u.test(ch);

export function parse(input: string): Query {
  const s = input;
  const clauses: Clause[] = [];
  let i = 0;
  const n = s.length;

  /** Reads a quoted run starting after the opening quote; returns [text, next index]. */
  const quoted = (from: number): [string, number] => {
    const close = s.indexOf('"', from);
    return close < 0 ? [s.slice(from), n] : [s.slice(from, close), close + 1];
  };
  const run = (from: number): [string, number] => {
    let j = from;
    while (j < n && !isSpace(s[j] as string)) j++;
    return [s.slice(from, j), j];
  };

  while (i < n) {
    if (isSpace(s[i] as string)) {
      i++;
      continue;
    }
    let neg = false;
    if (s[i] === "-" && i + 1 < n && !isSpace(s[i + 1] as string)) {
      neg = true;
      i++;
    }
    if (s[i] === '"') {
      const [text, next] = quoted(i + 1);
      clauses.push({ kind: "phrase", neg, text });
      i = next;
      continue;
    }
    const [word, next] = run(i);
    const colon = word.indexOf(":");
    const name = colon > 0 ? word.slice(0, colon).toLowerCase() : "";
    if (colon > 0 && FIELD_SET.has(name)) {
      const field = name as Field;
      const valueStart = i + colon + 1;
      if (s[valueStart] === '"') {
        const [value, after] = quoted(valueStart + 1);
        clauses.push({ kind: "field", neg, field, value, quoted: true });
        i = after;
        continue;
      }
      if (colon + 1 < word.length) {
        clauses.push({ kind: "field", neg, field, value: word.slice(colon + 1), quoted: false });
        i = next;
        continue;
      }
    }
    clauses.push({ kind: "term", neg, text: word });
    i = next;
  }
  return { clauses };
}

export function print(q: Query): string {
  return q.clauses
    .map((c) => {
      const sign = c.neg ? "-" : "";
      switch (c.kind) {
        case "term":
          return sign + c.text;
        case "phrase":
          return `${sign}"${c.text}"`;
        case "field":
          return `${sign}${c.field}:${c.quoted ? `"${c.value}"` : c.value}`;
        default:
          return c satisfies never;
      }
    })
    .join(" ");
}
