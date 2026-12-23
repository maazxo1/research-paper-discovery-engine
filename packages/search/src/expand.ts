/**
 * Citation expansion (doc 06 §8, plan step 3.11): from the top results of a Deep Search
 * round, add the papers that several of them cite or are cited by. A paper reached from two
 * or more seeds is a candidate the text engines missed but the literature ties to the
 * topic (the co-citation and bibliographic coupling signals, Boyack & Klavans 2010).
 *
 * Reads one graph block per seed (OUT and IN lists, doc 04 §9) through `CitationGraph`, so
 * the cost is bounded by MAX_SEEDS reads. `graph_hits` (the number of seeds that reach a
 * paper) becomes a ranking feature for the next round. Wired into DeepSearchDO later.
 */

export const MAX_SEEDS = 20;
export const MAX_EXPANDED = 40;
export const MIN_SEED_HITS = 2;

/** The in-corpus citation lists of one paper, ascending doc ids. */
export interface CitationLinks {
  /** Papers it cites. */
  readonly out: ArrayLike<number>;
  /** Papers citing it. */
  readonly in: ArrayLike<number>;
}

export interface CitationGraph {
  links(doc: number): Promise<CitationLinks>;
}

export interface Expanded {
  readonly doc: number;
  /** Distinct seeds linked to this paper, in either direction. */
  readonly graph_hits: number;
  /** Seeds this paper cites plus seeds citing it (a paper can do both). */
  readonly edges: number;
}

export interface ExpandOptions {
  readonly maxSeeds?: number;
  readonly max?: number;
  readonly minHits?: number;
}

/**
 * Papers linked to at least `minHits` distinct seeds, excluding the seeds themselves; most
 * seeds first, then most edges, then lowest doc id (deterministic). Duplicate seeds count
 * once; only the first `maxSeeds` distinct seeds are read.
 */
export async function expandByCitations(
  seeds: readonly number[],
  graph: CitationGraph,
  opts: ExpandOptions = {},
): Promise<Expanded[]> {
  const maxSeeds = opts.maxSeeds ?? MAX_SEEDS;
  const max = opts.max ?? MAX_EXPANDED;
  const minHits = opts.minHits ?? MIN_SEED_HITS;
  if (!(Number.isInteger(maxSeeds) && maxSeeds >= 0)) throw new RangeError("expand: maxSeeds");
  if (!(Number.isInteger(max) && max >= 0)) throw new RangeError("expand: max");
  if (!(Number.isInteger(minHits) && minHits >= 1)) throw new RangeError("expand: minHits");

  const used = [...new Set(seeds)].slice(0, maxSeeds);
  const seedSet = new Set(used);
  const links = await Promise.all(used.map((s) => graph.links(s)));

  const hits = new Map<number, number>();
  const edges = new Map<number, number>();
  for (const l of links) {
    const reached = new Set<number>();
    for (const list of [l.out, l.in]) {
      for (let i = 0; i < list.length; i++) {
        const d = list[i] as number;
        if (seedSet.has(d)) continue;
        edges.set(d, (edges.get(d) ?? 0) + 1);
        reached.add(d);
      }
    }
    for (const d of reached) hits.set(d, (hits.get(d) ?? 0) + 1);
  }

  const out: Expanded[] = [];
  for (const [doc, h] of hits) {
    if (h >= minHits) out.push({ doc, graph_hits: h, edges: edges.get(doc) ?? 0 });
  }
  out.sort((a, b) => b.graph_hits - a.graph_hits || b.edges - a.edges || a.doc - b.doc);
  return out.slice(0, max);
}
