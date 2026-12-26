/**
 * Candidates for tuning the citation boost and the surname rule (ADR-047): every query's
 * ranked pool with its model scores and both citation signals, so the strengths can be compared
 * without running the searches again (`rpde full boost ...`).
 *
 *   tsx src/boost.ts --in out/full --set gen|judge --site out/full/site --ratio 1
 *     {set}/queries.parsed.jsonl + {set}/qvec.f4.npy -> {set}/boost.r{ratio}.jsonl
 */
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { HotSet, openIndex } from "@rpde/index-access";
import { plan as makePlan } from "@rpde/query-parser";
import { priorLevel } from "@rpde/ranking";
import { AccumulatorPool, BROWSER_BUDGET } from "@rpde/search";
import { dirSource, parseNpyF32 } from "./disk.js";
import { loadStatic } from "./ltr.js";
import { ltrRun } from "./ltr-order.js";
import type { JudgedQueryIn } from "./pool.js";
import { quickSearch } from "./quick.js";

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      in: { type: "string" },
      site: { type: "string" },
      set: { type: "string" },
      ratio: { type: "string", default: "1" },
    },
  });
  if (!values.in || !values.site || (values.set !== "gen" && values.set !== "judge")) {
    throw new Error("usage: boost.ts --in dir --site dir --set gen|judge [--ratio 1]");
  }
  const ratio = Number(values.ratio);
  if (!(ratio > 0)) throw new RangeError("--ratio must be positive");
  const dir = join(resolve(values.in), values.set);
  const queries = (await readFile(join(dir, "queries.parsed.jsonl"), "utf8"))
    .split("\n")
    .filter((l) => l !== "")
    .map((l) => JSON.parse(l) as JudgedQueryIn);
  const vectors = parseNpyF32(new Uint8Array(await readFile(join(dir, "qvec.f4.npy"))));
  if (vectors.rows !== queries.length) throw new Error("one query vector per query");
  const source = dirSource(resolve(values.site));
  const handle = await openIndex(source);
  const hot = new HotSet(handle, source);
  await hot.prepare();
  const model = await hot.loadModel();
  if (model === null) throw new Error("the index has no learned ranker");
  const lookup = await loadStatic(handle, source);
  const acc = new AccumulatorPool();
  const out: string[] = [];
  for (const [i, q] of queries.entries()) {
    const plan = makePlan(q.query);
    const r = await quickSearch(source, handle, hot, plan, vectors.row(i), acc, {
      ...BROWSER_BUDGET,
      nameRatio: ratio,
    });
    const run = ltrRun(model, plan, r, handle.manifest.corpus.n_docs, lookup, null);
    const level = (f: "citesLog" | "citePctlAge") =>
      run.ranked.map((e) => {
        const s = lookup(e.id);
        if (s === null) throw new Error(`no features for paper ${e.id}`);
        return priorLevel(s.src[f](s.i));
      });
    out.push(
      JSON.stringify({
        qid: q.qid,
        ids: run.ranked.map((e) => e.id),
        model: [...run.model],
        cites: level("citesLog"),
        pctl: level("citePctlAge"),
        lex: r.lex === null ? [] : [...r.lex.ids.slice(0, 10)],
        dense: r.dense === null ? [] : [...r.dense.ids.slice(0, 10)],
        names: r.lex?.names ?? [],
        reads: r.reads,
        bytes: r.bytes,
      }),
    );
  }
  const dest = join(dir, `boost.r${values.ratio}.jsonl`);
  await writeFile(dest, `${out.join("\n")}\n`);
  console.log(`${dest}: ${out.length} queries`);
}

main().catch((e: unknown) => {
  console.error(e);
  process.exit(1);
});
