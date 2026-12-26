/**
 * The surname experiment (ADR-044): the served order with and without name guesses, on
 * author cases ("surname + two topic words") and on judged queries.
 *
 *   tsx src/names.ts prepare --cases f.jsonl            → f.parsed.jsonl (text to embed)
 *   tsx src/names.ts run --site d --cases f.jsonl --qvec f.npy --kind author|judged
 *
 * Author cases report the share found in the top 10; judged queries nDCG@10 (exponential
 * gain, unjudged papers skipped) with a paired randomisation test. Both report reads.
 */
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { HotSet, openIndex } from "@rpde/index-access";
import { plan as makePlan } from "@rpde/query-parser";
import { AccumulatorPool, BROWSER_BUDGET } from "@rpde/search";
import { dirSource, parseNpyF32 } from "./disk.js";
import { loadStatic } from "./ltr.js";
import { ltrOrder, servedPrior } from "./ltr-order.js";
import { quickSearch } from "./quick.js";

interface Case {
  readonly query: string;
  readonly expect?: number;
  readonly grades?: Readonly<Record<string, number>>;
}

export function ndcg10(ids: readonly number[], grades: Readonly<Record<string, number>>): number {
  const dcg = (gs: readonly number[]) =>
    gs.slice(0, 10).reduce((s, g, i) => s + (2 ** g - 1) / Math.log2(i + 2), 0);
  const ideal = dcg(Object.values(grades).sort((a, b) => b - a));
  return ideal === 0 ? 0 : dcg(ids.map((d) => grades[String(d)] ?? 0)) / ideal;
}

/** Two-sided paired sign-flip randomisation test, deterministic. */
export function pValue(d: readonly number[], rounds = 20_000): number {
  const obs = Math.abs(d.reduce((a, b) => a + b, 0));
  let seed = 20261226;
  const rnd = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  let hit = 0;
  for (let r = 0; r < rounds; r++) {
    let s = 0;
    for (const x of d) s += rnd() < 0.5 ? x : -x;
    if (Math.abs(s) >= obs - 1e-12) hit++;
  }
  return (hit + 1) / (rounds + 1);
}

const mean = (a: readonly number[]): number => a.reduce((s, x) => s + x, 0) / a.length;

async function main(): Promise<void> {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: {
      cases: { type: "string" },
      site: { type: "string" },
      qvec: { type: "string" },
      kind: { type: "string" },
    },
  });
  if (!values.cases) throw new Error("--cases is required");
  const file = resolve(values.cases);
  const cases = (await readFile(file, "utf8"))
    .split("\n")
    .filter((l) => l !== "")
    .map((l) => JSON.parse(l) as Case);
  if (positionals[0] === "prepare") {
    const rows = cases.map((c) => ({ ...c, dense_text: makePlan(c.query).denseText }));
    await writeFile(
      file.replace(/\.jsonl$/, ".parsed.jsonl"),
      `${rows.map((r) => JSON.stringify(r)).join("\n")}\n`,
    );
    return;
  }
  if (!values.site || !values.qvec) throw new Error("--site and --qvec are required");
  const vectors = parseNpyF32(new Uint8Array(await readFile(resolve(values.qvec))));
  if (vectors.rows !== cases.length) throw new Error("one query vector per case");
  const source = dirSource(resolve(values.site));
  const handle = await openIndex(source);
  const hot = new HotSet(handle, source);
  await hot.prepare();
  const model = await hot.loadModel();
  const prior = await servedPrior(hot);
  if (model === null) throw new Error("the index has no learned ranker");
  const lookup = await loadStatic(handle, source);
  const pool = new AccumulatorPool();

  const run = async (nameGuesses: number) => {
    const score: number[] = [];
    const reads: number[] = [];
    const bytes: number[] = [];
    let used = 0;
    for (const [i, c] of cases.entries()) {
      const plan = makePlan(c.query);
      const r = await quickSearch(source, handle, hot, plan, vectors.row(i), pool, {
        ...BROWSER_BUDGET,
        nameGuesses,
      });
      const ids = ltrOrder(model, plan, r, handle.manifest.corpus.n_docs, lookup, prior).map(
        (e) => e.id,
      );
      score.push(
        values.kind === "author"
          ? Number(ids.slice(0, 10).includes(c.expect as number))
          : // Condensed: papers nobody judged are skipped, not counted as irrelevant. The pool
            // was built without name guesses, so counting them as 0 would penalise any change.
            ndcg10(
              ids.filter((d) => String(d) in (c.grades ?? {})),
              c.grades ?? {},
            ),
      );
      reads.push(r.reads);
      bytes.push(r.bytes);
      if ((r.lex?.names.length ?? 0) > 0) used++;
    }
    return { score, reads, bytes, used };
  };
  const off = await run(0);
  const on = await run(BROWSER_BUDGET.nameGuesses);
  const d = on.score.map((x, i) => x - (off.score[i] as number));
  const line = (n: string, r: typeof on) =>
    `${n}: ${values.kind === "author" ? "found in top 10" : "nDCG@10"} ${mean(r.score).toFixed(4)}, ` +
    `reads ${mean(r.reads).toFixed(1)} (max ${Math.max(...r.reads)}), ${(mean(r.bytes) / 1024).toFixed(0)} KiB`;
  console.log(`${cases.length} cases; a name was used in ${on.used}`);
  console.log(line("off", off));
  console.log(line("on ", on));
  console.log(
    `better ${d.filter((x) => x > 1e-9).length}, worse ${d.filter((x) => x < -1e-9).length}, p = ${pValue(d).toFixed(4)}`,
  );
  for (const [i, x] of d.entries())
    if (x < -0.05) console.log(`  worse ${x.toFixed(2)}  ${cases[i]?.query}`);
}

if (process.argv[1]?.endsWith("names.ts")) {
  main().catch((e: unknown) => {
    console.error(e);
    process.exit(1);
  });
}
