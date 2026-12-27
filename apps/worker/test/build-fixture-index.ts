/**
 * Writes the 600-paper fixture index (tools/index-builder/test/fixture.ts) to a directory,
 * laid out exactly as the deployed static assets. vitest.config.ts runs this in Node before
 * the workerd tests start, and serves the directory as the ASSETS binding.
 *
 * Usage: build-fixture-index <out-dir> <expect.json> [--foreign-model]
 *
 * The fixture's vectors are random. The workerd tests mock Workers AI, so there the fixture
 * claims the Worker's model and the dense path runs. `wrangler dev` (the e2e site) calls the
 * real Workers AI, whose query vectors mean nothing against random documents: with
 * --foreign-model the index records a model of its own, both sides skip dense retrieval
 * (ADR-030), and an e2e run spends no neurons and does not depend on a Cloudflare login.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { buildIndex } from "@rpde/index-builder";
import { fixtureCorpus, fixtureLtr } from "@rpde/index-builder/fixture";
import { paperKey, paths } from "@rpde/index-format";
import { EMBED_DIM, EMBED_MODEL, QUERY_INSTRUCTION } from "../src/embedder.js";

const [out, expectFile, ...flags] = process.argv.slice(2);
const foreignModel = flags.includes("--foreign-model");
if (!out || !expectFile) throw new Error("usage: build-fixture-index <out-dir> <expect.json>");
const base = fixtureCorpus();
// The worker uses an index's vectors only if they match its query embedder (embedderMatches);
// the fixture's random vectors stand in for that model's, so they must have its dimension.
if (base.meta.dim !== EMBED_DIM) throw new Error(`fixture dim ${base.meta.dim} != ${EMBED_DIM}`);
const corpus = {
  ...base,
  meta: foreignModel
    ? { ...base.meta, model: "fixture/random-vectors", query_instruction: null }
    : { ...base.meta, model: EMBED_MODEL, query_instruction: QUERY_INSTRUCTION },
};
const { files, manifest } = buildIndex(corpus, {
  indexVersion: 1,
  builtAt: "2026-12-23T00:00:00Z",
  gitSha: "test",
  snapshot: "fixture",
  skipAnnGate: true,
  // A real LightGBM model over the production features (packages/ranking test fixture).
  ltr: fixtureLtr(),
  boost: 1,
});
for (const f of [
  ...files,
  { path: paths.manifest, bytes: Buffer.from(JSON.stringify(manifest)) },
]) {
  const p = join(out, f.path);
  mkdirSync(dirname(p), { recursive: true });
  writeFileSync(p, f.bytes);
}

// What the workerd tests check against (they cannot load the fixture module: it reads files).
const pick = (d: (typeof corpus.docs)[number]) => ({
  doc: d.docId,
  key: paperKey(d),
  doi: d.doi,
  title: d.title,
  abstract: d.abstract,
  nAuthors: d.authors.length,
  year: d.year,
});
const withDoi = corpus.docs.find((d) => d.doi !== "");
if (withDoi === undefined) throw new Error("fixture has no DOI");
writeFileSync(
  expectFile,
  JSON.stringify({
    paper42: pick(corpus.docs[42] as (typeof corpus.docs)[number]),
    withDoi: pick(withDoi),
    retracted: pick(corpus.docs[13] as (typeof corpus.docs)[number]),
  }),
);
