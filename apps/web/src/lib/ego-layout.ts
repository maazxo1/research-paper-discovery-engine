/**
 * Layout of the citation map (plan step 3.10): a force layout anchored in time and in
 * relationship. Each paper is pulled towards its publication year on the x axis, so older
 * work settles left and newer work right, and towards a band on the y axis: papers citing
 * this one above it, its references below, similar papers level with it. Repulsion and the
 * citation links arrange papers within a band.
 *
 * The layout is computed once, in small chunks that yield to the browser between them (no
 * long frames, nothing animates, so reduced motion needs no special case), and it is
 * deterministic: d3-force seeds its jiggle from a fixed LCG.
 */
import type { EgoEdge, EgoGraph, EgoRole, PaperSummary } from "@rpde/index-access";
import {
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
  type SimulationLinkDatum,
  type SimulationNodeDatum,
} from "d3-force";
import { yieldToMain } from "./yield.js";

export interface MapNode {
  readonly doc: number;
  readonly role: EgoRole;
  readonly roles: readonly EgoRole[];
  readonly paper: PaperSummary | null;
  readonly r: number;
  x: number;
  y: number;
}

export interface MapLayout {
  readonly nodes: readonly MapNode[];
  readonly edges: readonly (EgoEdge & { readonly a: MapNode; readonly b: MapNode })[];
  readonly width: number;
  readonly height: number;
  /** Year → x, and the years spanned (null when no node has a year). */
  readonly yearX: (year: number) => number;
  readonly years: readonly [number, number] | null;
}

export interface LayoutOptions {
  readonly width: number;
  readonly height: number;
  readonly ticks?: number;
  /** Ticks between yields (about 2 ms each at 150 nodes on a 4× slowed CPU). */
  readonly chunk?: number;
  readonly yieldFn?: () => Promise<void>;
}

export const MARGIN = { x: 40, top: 24, bottom: 36 } as const;

/** The role a node is drawn as when it has several: the most specific to this paper. */
const ROLE_ORDER: readonly EgoRole[] = ["center", "similar", "citation", "reference"];
export const primaryRole = (roles: readonly EgoRole[]): EgoRole =>
  ROLE_ORDER.find((r) => roles.includes(r)) ?? "reference";

/**
 * Node radius: others grow with log citations up to 11 px (about 100k citations); the paper
 * itself is always the largest.
 */
export const radius = (role: EgoRole, cites: number): number =>
  role === "center" ? 13 : Math.min(11, 3 + 1.6 * Math.log10(1 + Math.max(0, cites)));

type SimNode = SimulationNodeDatum & { i: number; tx: number; ty: number };

/** Vertical band of each role, as a share of the drawing height above (−) or below (+). */
export const BAND: Readonly<Record<EgoRole, number>> = {
  center: 0,
  citation: -0.3,
  similar: 0,
  reference: 0.3,
};

export async function layoutEgo(g: EgoGraph, o: LayoutOptions): Promise<MapLayout> {
  const ticks = o.ticks ?? 240;
  const chunk = o.chunk ?? 30;
  const yieldFn = o.yieldFn ?? yieldToMain;
  const { width, height } = o;

  const yrs = g.nodes.flatMap((n) => (n.paper?.year == null ? [] : [n.paper.year]));
  const years: [number, number] | null =
    yrs.length === 0 ? null : [Math.min(...yrs), Math.max(...yrs)];
  const span = years === null ? 1 : Math.max(1, years[1] - years[0]);
  const x0 = MARGIN.x;
  const x1 = width - MARGIN.x;
  const yearX = (y: number) =>
    years === null ? width / 2 : x0 + ((y - years[0]) / span) * (x1 - x0);
  const inner = height - MARGIN.top - MARGIN.bottom;
  const midY = MARGIN.top + inner / 2;

  const nodes: MapNode[] = g.nodes.map((n) => {
    const role = primaryRole(n.roles);
    return {
      doc: n.doc,
      role,
      roles: n.roles,
      paper: n.paper,
      r: radius(role, n.paper?.cites ?? 0),
      x: 0,
      y: 0,
    };
  });
  const byDoc = new Map(nodes.map((n, i) => [n.doc, i]));
  const sim: SimNode[] = nodes.map((n, i) => {
    const year = n.paper?.year;
    const tx = year == null ? width / 2 : yearX(year);
    const ty = midY + BAND[n.role] * inner;
    // Start at the target, spread a little by index (deterministic).
    const s: SimNode = { i, tx, ty, x: tx, y: ty + ((i % 9) - 4) * 5 };
    if (n.role === "center") {
      s.fx = tx;
      s.fy = midY;
    }
    return s;
  });
  const links: SimulationLinkDatum<SimNode>[] = g.edges.flatMap((e) => {
    const a = byDoc.get(e.from);
    const b = byDoc.get(e.to);
    return a === undefined || b === undefined ? [] : [{ source: a, target: b }];
  });

  const simulation = forceSimulation(sim)
    .stop()
    .force("year", forceX<SimNode>((d) => d.tx).strength(0.45))
    .force("band", forceY<SimNode>((d) => d.ty).strength(0.12))
    .force("charge", forceManyBody<SimNode>().strength(-22))
    .force(
      "collide",
      forceCollide<SimNode>((d) => (nodes[d.i] as MapNode).r + 1.5),
    )
    .force(
      "link",
      forceLink<SimNode, SimulationLinkDatum<SimNode>>(links).distance(34).strength(0.03),
    );

  for (let done = 0; done < ticks; done += chunk) {
    simulation.tick(Math.min(chunk, ticks - done));
    if (done + chunk < ticks) await yieldFn();
  }

  const yMin = MARGIN.top;
  const yMax = height - MARGIN.bottom;
  for (const s of sim) {
    const n = nodes[s.i] as MapNode;
    n.x = Math.min(width - n.r, Math.max(n.r, s.x ?? s.tx));
    n.y = Math.min(yMax - n.r, Math.max(yMin + n.r, s.y ?? midY));
  }
  const edges = g.edges.flatMap((e) => {
    const a = byDoc.get(e.from);
    const b = byDoc.get(e.to);
    return a === undefined || b === undefined
      ? []
      : [{ ...e, a: nodes[a] as MapNode, b: nodes[b] as MapNode }];
  });
  return { nodes, edges, width, height, yearX, years };
}

/** The node under a point, if any (largest radius wins ties; a 4 px touch margin). */
export function nodeAt(layout: MapLayout, x: number, y: number): MapNode | null {
  let best: MapNode | null = null;
  let bestD = Number.POSITIVE_INFINITY;
  for (const n of layout.nodes) {
    const d = Math.hypot(n.x - x, n.y - y) - n.r;
    if (d <= 4 && d < bestD) {
      best = n;
      bestD = d;
    }
  }
  return best;
}

/** Year ticks for the axis: about `count` round years across the span. */
export function yearTicks(years: readonly [number, number] | null, count = 6): number[] {
  if (years === null) return [];
  const [a, b] = years;
  if (a === b) return [a];
  const raw = (b - a) / count;
  const step = [1, 2, 5, 10, 20, 50].find((s) => s >= raw) ?? 100;
  const out: number[] = [];
  for (let y = Math.ceil(a / step) * step; y <= b; y += step) out.push(y);
  return out;
}
