/**
 * Citation map (plan step 3.10): the paper, its references, citing papers and similar
 * papers, laid out along a time axis (lib/ego-layout.ts) on a canvas. Lazy-loaded: d3-force
 * and this page are fetched only when someone opens a map.
 *
 * The canvas is a picture; the list next to it carries every paper as a link, in the same
 * groups, so keyboard and screen-reader users get the same content. Hovering or focusing a
 * paper in either place highlights it and its citations in both.
 */
import type { EgoGraph, EgoRole } from "@rpde/index-access";
import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate, useParams } from "@tanstack/react-router";
import { useEffect, useMemo, useRef, useState } from "react";
import { useIndexClient } from "../context.js";
import { displayTitle } from "../lib/display-text.js";
import {
  layoutEgo,
  MARGIN,
  type MapLayout,
  type MapNode,
  nodeAt,
  yearTicks,
} from "../lib/ego-layout.js";
import { egoQuery } from "../lib/index-client.js";
import { Failure, NotFound } from "./Paper.js";

const INK = "#1c1a16";
const INK_FAINT = "#6b6456";
const RULE = "#cfc5b3";
const ACCENT = "#b8361a";
const ACCENT_DEEP = "#8f2812";
const CARD = "#faf6ee";

const ROLE_LABEL: Record<EgoRole, string> = {
  center: "This paper",
  similar: "Similar",
  citation: "Cites it",
  reference: "Cited by it",
};

export function GraphRoute() {
  const { _splat: key = "" } = useParams({ strict: false }) as { _splat?: string };
  const client = useIndexClient();
  const q = useQuery(egoQuery(client, key));
  const center = q.data?.nodes[0]?.paper;

  useEffect(() => {
    document.title = center
      ? `Citation map: ${displayTitle(center.title)} · RPDE`
      : "Citation map · RPDE";
  }, [center]);

  if (q.isPending) return <MapSkeleton />;
  if (q.isError) return <Failure message={(q.error as Error).message} />;
  if (q.data === null) return <NotFound paperKey={key} />;
  return <CitationMap graph={q.data} paperKey={key} />;
}

function CitationMap({ graph, paperKey }: { graph: EgoGraph; paperKey: string }) {
  const center = graph.nodes[0];
  const [hot, setHot] = useState<number | null>(null);
  const counts = useMemo(() => {
    const c: Record<EgoRole, number> = { center: 0, similar: 0, citation: 0, reference: 0 };
    for (const n of graph.nodes) for (const r of n.roles) c[r]++;
    return c;
  }, [graph]);
  const cites = graph.edges.filter((e) => e.kind === "cites").length;
  // Pointer highlights follow real movement only: browsers fire synthetic enter/leave
  // events when focus scrolls the list under a resting pointer, and those must not steal
  // the highlight from the keyboard.
  const pointerInList = useRef(false);
  const pointerHot = (doc: number) => {
    pointerInList.current = true;
    if (doc !== hot) setHot(doc);
  };

  return (
    <article>
      <p className="smallcaps text-accent">Citation map</p>
      <h1 className="display mt-2 max-w-[40ch] text-3xl leading-tight font-medium text-balance">
        <Link to="/p/$" params={{ _splat: paperKey }} className="hover:text-accent-deep">
          {displayTitle(center?.paper?.title ?? "")}
        </Link>
      </h1>
      <p className="mt-3 max-w-[70ch] text-sm leading-relaxed text-ink-soft">
        {graph.nodes.length - 1} papers around it, placed by publication year from left to right.
        Papers citing it sit above, its references below, similar papers level with it. Lines are
        citations; dashed lines join similar papers.
      </p>

      <div className="mt-8 grid gap-10 xl:grid-cols-[minmax(0,1fr)_22rem]">
        <figure className="min-w-0">
          <MapCanvas graph={graph} hot={hot} onHot={setHot} />
          <figcaption className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-faint">
            <Legend kind="center" />
            <Legend kind="similar" />
            <Legend kind="citation" />
            <Legend kind="reference" />
            <span className="font-mono">
              {cites} citations shown
              {graph.edgesPartial ? " (some links between neighbours not loaded)" : ""}
            </span>
          </figcaption>
        </figure>

        <nav
          aria-label="Papers in the map"
          className="min-w-0"
          onPointerLeave={() => {
            if (pointerInList.current) setHot(null);
            pointerInList.current = false;
          }}
        >
          {(["similar", "citation", "reference"] as const).map((role) => (
            <RoleList
              key={role}
              role={role}
              graph={graph}
              total={
                role === "similar"
                  ? graph.totals.similar
                  : role === "citation"
                    ? graph.totals.citations
                    : graph.totals.references
              }
              shown={counts[role]}
              hot={hot}
              onFocusHot={setHot}
              onPointerHot={pointerHot}
            />
          ))}
        </nav>
      </div>
    </article>
  );
}

function Legend({ kind }: { kind: EgoRole }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <svg width="12" height="12" aria-hidden="true">
        <Swatch kind={kind} />
      </svg>
      {ROLE_LABEL[kind]}
    </span>
  );
}

function Swatch({ kind }: { kind: EgoRole }) {
  if (kind === "similar") {
    return <circle cx="6" cy="6" r="4.2" fill={CARD} stroke={ACCENT_DEEP} strokeWidth="1.6" />;
  }
  const fill = kind === "center" ? ACCENT : kind === "citation" ? INK : INK_FAINT;
  return <circle cx="6" cy="6" r="5" fill={fill} />;
}

function RoleList({
  role,
  graph,
  total,
  shown,
  hot,
  onFocusHot,
  onPointerHot,
}: {
  role: Exclude<EgoRole, "center">;
  graph: EgoGraph;
  total: number;
  shown: number;
  hot: number | null;
  onFocusHot: (doc: number | null) => void;
  onPointerHot: (doc: number) => void;
}) {
  const items = graph.nodes.filter((n) => n.roles.includes(role) && n.paper !== null);
  if (items.length === 0) return null;
  const id = `map-${role}`;
  return (
    <section aria-labelledby={id} className="mb-8">
      <div className="flex items-baseline justify-between border-b border-ink pb-1.5">
        <h2 id={id} className="smallcaps text-ink">
          {ROLE_LABEL[role]}
        </h2>
        <span className="font-mono text-xs text-ink-faint">
          {shown < total ? `${shown} of ${total.toLocaleString("en")}` : total}
        </span>
      </div>
      <ol className="mt-1 divide-y divide-rule/70">
        {items.map((n) => (
          <li key={n.doc}>
            <Link
              to="/p/$"
              params={{ _splat: n.paper?.key ?? "" }}
              data-doc={n.doc}
              aria-current={hot === n.doc ? "true" : undefined}
              onPointerMove={() => onPointerHot(n.doc)}
              onFocus={() => onFocusHot(n.doc)}
              onBlur={() => onFocusHot(null)}
              className="flex min-h-11 items-baseline gap-3 py-1.5 text-sm leading-snug hover:text-accent-deep aria-[current=true]:text-accent-deep"
            >
              <span className="w-10 shrink-0 font-mono text-xs text-ink-faint">
                {n.paper?.year ?? "—"}
              </span>
              <span className="min-w-0">{displayTitle(n.paper?.title ?? "")}</span>
            </Link>
          </li>
        ))}
      </ol>
    </section>
  );
}

function MapCanvas({
  graph,
  hot,
  onHot,
}: {
  graph: EgoGraph;
  hot: number | null;
  onHot: (doc: number | null) => void;
}) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);
  const [layout, setLayout] = useState<MapLayout | null>(null);
  const navigate = useNavigate();
  const height = width < 640 ? 380 : 540;
  // The node under the pointer, as last reported. Only a change is reported: browsers send
  // synthetic pointer moves when the page under a resting pointer changes, and those must
  // not clear a highlight that keyboard focus set in the list.
  const underPointer = useRef<number | null>(null);
  const pointerOver = (doc: number | null) => {
    if (doc === underPointer.current) return;
    underPointer.current = doc;
    onHot(doc);
  };

  useEffect(() => {
    const el = wrap.current;
    if (el === null) return;
    const ro = new ResizeObserver(([e]) => {
      if (e) setWidth(Math.round(e.contentRect.width));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (width === 0) return;
    let live = true;
    void layoutEgo(graph, { width, height }).then((l) => {
      if (live) setLayout(l);
    });
    return () => {
      live = false;
    };
  }, [graph, width, height]);

  useEffect(() => {
    const c = canvas.current;
    if (c === null || layout === null) return;
    draw(c, layout, hot);
  }, [layout, hot]);

  const hotNode = layout?.nodes.find((n) => n.doc === hot) ?? null;
  const pointAt = (e: React.MouseEvent<HTMLCanvasElement>): MapNode | null => {
    if (layout === null) return null;
    const r = e.currentTarget.getBoundingClientRect();
    return nodeAt(layout, e.clientX - r.left, e.clientY - r.top);
  };

  return (
    <div ref={wrap} className="relative min-w-0 border-y border-ink bg-card/60">
      <canvas
        ref={canvas}
        role="img"
        aria-label={`Citation map of ${graph.nodes.length - 1} related papers by year. The list beside it has every paper.`}
        data-nodes={layout?.nodes.length ?? 0}
        data-edges={layout?.edges.length ?? 0}
        style={{ width: "100%", height, cursor: hotNode ? "pointer" : "default" }}
        onPointerMove={(e) => pointerOver(pointAt(e)?.doc ?? null)}
        onPointerLeave={() => pointerOver(null)}
        onClick={(e) => {
          const n = pointAt(e);
          if (n?.paper) void navigate({ to: "/p/$", params: { _splat: n.paper.key } });
        }}
      />
      {layout === null && (
        <output className="absolute inset-0 grid place-items-center text-sm text-ink-faint">
          Arranging papers…
        </output>
      )}
      {hotNode?.paper && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute z-10 max-w-72 border border-ink bg-card px-3 py-2 text-xs leading-snug shadow-[3px_3px_0_var(--color-rule)]"
          style={{
            left: Math.max(4, Math.min(hotNode.x - 24, width - 292)),
            // Above the node in the lower half, below it in the upper half: never over it.
            ...(hotNode.y > height / 2
              ? { bottom: height - hotNode.y + hotNode.r + 10 }
              : { top: hotNode.y + hotNode.r + 10 }),
          }}
        >
          <span className="display block text-sm font-medium">
            {displayTitle(hotNode.paper.title)}
          </span>
          <span className="mt-1 block text-ink-faint">
            {hotNode.paper.year ?? "Undated"} · {hotNode.paper.cites.toLocaleString("en")} citations
            · {hotNode.roles.map((r) => ROLE_LABEL[r]).join(", ")}
          </span>
        </div>
      )}
    </div>
  );
}

function draw(c: HTMLCanvasElement, l: MapLayout, hot: number | null): void {
  const dpr = window.devicePixelRatio || 1;
  if (c.width !== l.width * dpr || c.height !== l.height * dpr) {
    c.width = l.width * dpr;
    c.height = l.height * dpr;
  }
  const g = c.getContext("2d");
  if (g === null) return;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, l.width, l.height);

  // Year axis: hairlines and labels.
  g.font = '11px "IBM Plex Mono", ui-monospace, monospace';
  g.textAlign = "center";
  g.fillStyle = INK_FAINT;
  g.strokeStyle = RULE;
  g.lineWidth = 1;
  for (const y of yearTicks(l.years)) {
    const x = Math.round(l.yearX(y)) + 0.5;
    g.beginPath();
    g.moveTo(x, MARGIN.top - 8);
    g.lineTo(x, l.height - MARGIN.bottom + 6);
    g.stroke();
    g.fillText(String(y), x, l.height - 12);
  }

  const touches = (e: MapLayout["edges"][number]) =>
    hot !== null && (e.from === hot || e.to === hot);
  // Edges: quiet by default; the hovered paper's own citations in ink, on top.
  for (const pass of [false, true]) {
    for (const e of l.edges) {
      if (touches(e) !== pass) continue;
      g.beginPath();
      g.moveTo(e.a.x, e.a.y);
      g.lineTo(e.b.x, e.b.y);
      if (e.kind === "similar") {
        g.setLineDash([3, 3]);
        g.strokeStyle = pass ? ACCENT_DEEP : "rgba(143, 40, 18, 0.35)";
      } else {
        g.setLineDash([]);
        g.strokeStyle = pass
          ? INK
          : hot === null
            ? "rgba(28, 26, 22, 0.16)"
            : "rgba(28, 26, 22, 0.07)";
      }
      g.lineWidth = pass ? 1.4 : 1;
      g.stroke();
    }
  }
  g.setLineDash([]);

  // Nodes, smallest first so large papers stay readable on top.
  const order = [...l.nodes].sort((a, b) => a.r - b.r);
  for (const n of order) {
    const lit = hot === null || n.doc === hot || n.role === "center";
    g.globalAlpha = lit ? 1 : 0.45;
    g.beginPath();
    g.arc(n.x, n.y, n.r, 0, 2 * Math.PI);
    if (n.role === "similar") {
      g.fillStyle = CARD;
      g.fill();
      g.lineWidth = 1.8;
      g.strokeStyle = ACCENT_DEEP;
      g.stroke();
    } else {
      g.fillStyle = n.role === "center" ? ACCENT : n.role === "citation" ? INK : INK_FAINT;
      g.fill();
      g.lineWidth = 1;
      g.strokeStyle = CARD;
      g.stroke();
    }
    if (n.doc === hot) {
      g.beginPath();
      g.arc(n.x, n.y, n.r + 4, 0, 2 * Math.PI);
      g.lineWidth = 2;
      g.strokeStyle = ACCENT;
      g.stroke();
    }
  }
  g.globalAlpha = 1;
}

function MapSkeleton() {
  return (
    <div aria-busy="true">
      <output className="sr-only">Loading citation map…</output>
      <div className="shimmer h-3 w-32" />
      <div className="shimmer mt-4 h-10 w-2/3" />
      <div className="mt-8 grid gap-10 xl:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="shimmer h-[540px]" />
        <div className="space-y-3">
          {[0, 1, 2, 3, 4, 5].map((i) => (
            <div key={i} className="shimmer h-5" />
          ))}
        </div>
      </div>
    </div>
  );
}
