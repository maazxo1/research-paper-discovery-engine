/**
 * Ego graph of one paper (plan step 3.10, doc 03 §5): the paper, the papers it cites, the
 * papers citing it and its similar papers, with the citation edges among all of them.
 *
 * Cost is bounded up front: the paper's own graph block, the card blocks of the chosen
 * nodes, and graph blocks for at most `linkBlocks` of the blocks holding the most nodes
 * (the edges between neighbours). Edges of nodes outside those blocks are left out and the
 * result says so (`edgesPartial`); the view is still correct, only sparser.
 */
import { BLOCK_SHIFT } from "@rpde/index-format";

export type EgoRole = "center" | "reference" | "citation" | "similar";

export interface EgoNodeIds {
  readonly doc: number;
  /** A paper can be both a reference and similar, for example. */
  readonly roles: readonly EgoRole[];
}

export interface EgoEdge {
  /** Citing paper (for `cites`) or the center (for `similar`). */
  readonly from: number;
  readonly to: number;
  readonly kind: "cites" | "similar";
}

export interface EgoCaps {
  /** Papers per neighbour kind (default 50). */
  readonly perKind: number;
  /** Nodes in all, the center included (default 150). */
  readonly maxNodes: number;
  /** Extra graph blocks read for neighbour-to-neighbour edges (default 12). */
  readonly linkBlocks: number;
}

export const EGO_CAPS: EgoCaps = { perKind: 50, maxNodes: 150, linkBlocks: 12 };

export interface EgoInput {
  readonly center: number;
  /** Papers the center cites (ascending). */
  readonly out: ArrayLike<number>;
  /** Papers citing the center, with each one's citerank percentile. */
  readonly in: { readonly docs: ArrayLike<number>; readonly scores: ArrayLike<number> };
  /** Similar papers, best first. */
  readonly sim: readonly { readonly doc: number }[];
}

/**
 * The nodes of the ego graph, in priority order: similar papers first (the view's purpose
 * is discovery), then the most central citing papers, then references, taken round-robin
 * so a large reference list cannot crowd out the rest. Duplicates merge their roles.
 */
export function egoNodes(e: EgoInput, caps: EgoCaps = EGO_CAPS): EgoNodeIds[] {
  const sims = e.sim.slice(0, caps.perKind).map((s) => s.doc);
  const citers = Array.from(e.in.docs, (d, j) => ({ d, s: e.in.scores[j] as number }))
    .sort((a, b) => b.s - a.s || a.d - b.d)
    .slice(0, caps.perKind)
    .map((x) => x.d);
  const refs = Array.from(e.out).slice(0, caps.perKind);
  const roles = new Map<number, EgoRole[]>([[e.center, ["center"]]]);
  const lists: [EgoRole, number[]][] = [
    ["similar", sims],
    ["citation", citers],
    ["reference", refs],
  ];
  const longest = Math.max(sims.length, citers.length, refs.length);
  for (let i = 0; i < longest; i++) {
    for (const [role, list] of lists) {
      const d = list[i];
      if (d === undefined) continue;
      const r = roles.get(d);
      if (r !== undefined) {
        if (!r.includes(role)) r.push(role);
      } else if (roles.size < caps.maxNodes) {
        roles.set(d, [role]);
      }
    }
  }
  return [...roles].map(([doc, r]) => ({ doc, roles: r }));
}

/** Blocks to read for neighbour edges: the ones holding the most nodes, at most `n`. */
export function linkBlocksFor(docs: readonly number[], n: number): number[] {
  const count = new Map<number, number>();
  for (const d of docs) count.set(d >>> BLOCK_SHIFT, (count.get(d >>> BLOCK_SHIFT) ?? 0) + 1);
  return [...count]
    .sort((a, b) => b[1] - a[1] || a[0] - b[0])
    .slice(0, n)
    .map(([b]) => b);
}

/**
 * Edges among the nodes: the center's citations both ways, its similar papers, and the
 * citations of every node whose out-list was read (`outOf`). Each citation appears once.
 */
export function egoEdges(
  e: EgoInput,
  nodes: readonly EgoNodeIds[],
  outOf: ReadonlyMap<number, ArrayLike<number>>,
): EgoEdge[] {
  const inGraph = new Set(nodes.map((n) => n.doc));
  const seen = new Set<string>();
  const edges: EgoEdge[] = [];
  const cite = (from: number, to: number) => {
    if (from === to || !inGraph.has(from) || !inGraph.has(to)) return;
    const k = `${from}>${to}`;
    if (seen.has(k)) return;
    seen.add(k);
    edges.push({ from, to, kind: "cites" });
  };
  for (let i = 0; i < e.out.length; i++) cite(e.center, e.out[i] as number);
  for (let i = 0; i < e.in.docs.length; i++) cite(e.in.docs[i] as number, e.center);
  for (const [from, outs] of outOf) {
    for (let i = 0; i < outs.length; i++) cite(from, outs[i] as number);
  }
  for (const s of e.sim) {
    if (inGraph.has(s.doc) && s.doc !== e.center) {
      edges.push({ from: e.center, to: s.doc, kind: "similar" });
    }
  }
  return edges;
}
