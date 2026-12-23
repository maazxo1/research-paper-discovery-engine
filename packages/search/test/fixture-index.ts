import { type AssetSource, type IndexHandle, memorySource, openIndex } from "@rpde/index-access";
import { buildIndex } from "@rpde/index-builder";
import { fixtureCorpus } from "@rpde/index-builder/fixture";
import type { LexicalParams } from "@rpde/index-builder/lexical";
import { paths } from "@rpde/index-format";

export interface FixtureIndex {
  readonly corpus: ReturnType<typeof fixtureCorpus>;
  readonly built: ReturnType<typeof buildIndex>;
  readonly source: AssetSource;
  readonly handle: IndexHandle;
}

/** The 600-paper fixture index, with small pack/head limits so tails and pruning occur. */
export async function fixtureIndex(lexical: Partial<LexicalParams> = {}): Promise<FixtureIndex> {
  const corpus = fixtureCorpus();
  const built = buildIndex(corpus, {
    indexVersion: 1,
    builtAt: "2026-12-23T00:00:00Z",
    gitSha: "test",
    snapshot: "fixture",
    skipAnnGate: true,
    lexical: { headCapBytes: 64, packP99Bytes: 16 * 1024, tailFileBytes: 4 * 1024, ...lexical },
  });
  const files = [
    ...built.files,
    { path: paths.manifest, bytes: new TextEncoder().encode(JSON.stringify(built.manifest)) },
  ];
  const source = memorySource(files);
  return { corpus, built, source, handle: await openIndex(source) };
}
