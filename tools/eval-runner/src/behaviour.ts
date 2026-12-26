/**
 * Behaviour tests (doc 15 §3 step 6): small checks of what a searcher takes for granted,
 * in the spirit of Semantic Scholar's fixed-query benchmark. Cases are derived from the
 * corpus under test, so the same checks run on the 600-paper fixture in CI and on the real
 * index locally:
 *
 * - **title**: a paper's exact (corpus-unique) title finds that paper first;
 * - **author**: the first author's surname plus two topical title words finds the paper in
 *   the top 10.
 *
 * Thresholds were fixed before the first run (`THRESHOLDS`); a run below them fails.
 *
 *   tsx src/behaviour.ts prepare --in out/sample
 *     behaviour/cases.jsonl → behaviour/queries.parsed.jsonl (dense text to embed)
 *   tsx src/behaviour.ts run --in out/sample --site out/sample/site-v3 [--lexical-only]
 *     + behaviour/qvec.f4.npy → behaviour/report.json; exit 1 below a threshold
 */
import { readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { HotSet, openIndex, PaperReader } from "@rpde/index-access";
import { plan as makePlan } from "@rpde/query-parser";
import { AccumulatorPool, promoteExactTitle } from "@rpde/search";
import { dirSource, parseNpyF32 } from "./disk.js";
import { loadStatic } from "./ltr.js";
import { ltrOrder, servedPrior } from "./ltr-order.js";
import { quickSearch } from "./quick.js";

export type CaseKind = "title" | "author";

export interface BehaviourCase {
  readonly qid: number;
  readonly kind: CaseKind;
  readonly query: string;
  /** The paper the query must find. */
  readonly expect: number;
}

/** Rank the expected paper must reach, and the share of cases that must reach it. */
export const THRESHOLDS: Readonly<Record<CaseKind, { maxRank: number; minPass: number }>> = {
  title: { maxRank: 1, minPass: 0.95 },
  author: { maxRank: 10, minPass: 0.8 },
};

export interface KindReport {
  readonly cases: number;
  readonly passed: number;
  readonly rate: number;
  readonly maxRank: number;
  readonly minPass: number;
  readonly ok: boolean;
  /** Up to 10 failing cases, for the report. */
  readonly failures: readonly { qid: number; query: string; rank: number | null }[];
}

/** Results per page in the web app. */
const PAGE_SIZE = 20;

/** 1-based rank of `doc` in `ids`, or null. */
export function rankOf(ids: readonly number[], doc: number): number | null {
  const k = ids.indexOf(doc);
  return k < 0 ? null : k + 1;
}

/** Pass rates per kind from each case's rank (null = not retrieved). */
export function evaluate(
  cases: readonly BehaviourCase[],
  ranks: readonly (number | null)[],
): Record<CaseKind, KindReport> {
  const out = {} as Record<CaseKind, KindReport>;
  for (const kind of Object.keys(THRESHOLDS) as CaseKind[]) {
    const { maxRank, minPass } = THRESHOLDS[kind];
    const mine = cases.flatMap((c, i) => (c.kind === kind ? [{ c, r: ranks[i] ?? null }] : []));
    const passed = mine.filter(({ r }) => r !== null && r <= maxRank).length;
    const rate = mine.length === 0 ? 1 : passed / mine.length;
    out[kind] = {
      cases: mine.length,
      passed,
      rate,
      maxRank,
      minPass,
      ok: rate >= minPass,
      failures: mine
        .filter(({ r }) => r === null || r > maxRank)
        .slice(0, 10)
        .map(({ c, r }) => ({ qid: c.qid, query: c.query, rank: r })),
    };
  }
  return out;
}

const readJsonl = async <T>(path: string): Promise<T[]> =>
  (await readFile(path, "utf8"))
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l) => JSON.parse(l) as T);

async function main(): Promise<void> {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: {
      in: { type: "string" },
      site: { type: "string" },
      "lexical-only": { type: "boolean", default: false },
    },
  });
  const usage = "usage: behaviour.ts prepare --in dir | run --in dir --site dir [--lexical-only]";
  if (values.in === undefined) throw new Error(usage);
  const dir = join(resolve(values.in), "behaviour");
  const cases = await readJsonl<BehaviourCase>(join(dir, "cases.jsonl"));
  if (positionals[0] === "prepare") {
    const parsed = cases.map((c) => ({ ...c, dense_text: makePlan(c.query).denseText }));
    await writeFile(
      join(dir, "queries.parsed.jsonl"),
      `${parsed.map((q) => JSON.stringify(q)).join("\n")}\n`,
    );
    console.log(`parsed ${parsed.length} behaviour cases`);
    return;
  }
  if (positionals[0] !== "run" || values.site === undefined) throw new Error(usage);
  const lexicalOnly = values["lexical-only"] === true;
  const vectors = lexicalOnly
    ? null
    : parseNpyF32(new Uint8Array(await readFile(join(dir, "qvec.f4.npy"))));
  if (vectors !== null && vectors.rows !== cases.length) {
    throw new Error("one query vector per behaviour case");
  }
  const source = dirSource(resolve(values.site));
  const handle = await openIndex(source);
  const hot = new HotSet(handle, source);
  await hot.prepare();
  // Score the order users get: the index's learned ranker when it ships one, else RRF.
  const model = await hot.loadModel();
  const prior = await servedPrior(hot);
  const lookup = model === null ? null : await loadStatic(handle, source);
  const pool = new AccumulatorPool();
  const papers = new PaperReader(handle, source);
  const ranks: (number | null)[] = [];
  for (const [i, c] of cases.entries()) {
    const r = await quickSearch(
      source,
      handle,
      hot,
      makePlan(c.query),
      vectors === null ? null : vectors.row(i),
      pool,
    );
    const order =
      model !== null && lookup !== null
        ? ltrOrder(model, makePlan(c.query), r, handle.manifest.corpus.n_docs, lookup, prior)
        : r.fusedNoDiv;
    // As the page shows them: an exact title among the first page's rows goes first.
    const ids = order.map((e) => e.id);
    const page = ids.slice(0, PAGE_SIZE);
    const { cards } = await papers.cardsOf(page);
    const shown = promoteExactTitle(c.query, page, (d) => cards.get(d)?.title ?? null);
    ranks.push(rankOf([...shown, ...ids.slice(PAGE_SIZE)], c.expect));
  }
  const ranker = model === null ? null : model.meta.modelVersion;
  const report = { lexicalOnly, ranker, kinds: evaluate(cases, ranks) };
  await writeFile(join(dir, "report.json"), `${JSON.stringify(report, null, 1)}\n`);
  console.log(`order: ${ranker === null ? "RRF (no learned ranker)" : `learned ranker ${ranker}`}`);
  for (const [kind, k] of Object.entries(report.kinds)) {
    console.log(
      `${kind}: ${k.passed}/${k.cases} within rank ${k.maxRank} (${(100 * k.rate).toFixed(1)}%, needs ${100 * k.minPass}%) ${k.ok ? "ok" : "FAIL"}`,
    );
  }
  if (!Object.values(report.kinds).every((k) => k.ok)) process.exit(1);
}

if (process.argv[1]?.endsWith("behaviour.ts")) {
  main().catch((e: unknown) => {
    console.error(e);
    process.exit(1);
  });
}
