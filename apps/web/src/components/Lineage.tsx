/**
 * The home page's figure: nine well-known papers in order of year, with an arc wherever one cites
 * another. The links are the ones in the index (read from v5 on 2026-12-27), so an arc missing
 * here is missing there too. The narrowest screens get the list alone. Pointing at a paper, or focusing it, shows its own links.
 */
import { Link } from "@tanstack/react-router";
import { type CSSProperties, useState } from "react";

const PAPERS = [
  { key: "arxiv:1310.4546", year: 2013, name: "Word2vec", gist: "Words as points in space" },
  {
    key: "arxiv:1406.1078",
    year: 2014,
    name: "RNN encoder–decoder",
    gist: "One sequence in, another out",
  },
  {
    key: "arxiv:1409.0473",
    year: 2014,
    name: "Attention",
    gist: "A translator that learns where to look",
  },
  {
    key: "arxiv:1512.03385",
    year: 2016,
    name: "ResNet",
    gist: "Very deep networks that still train",
  },
  { key: "arxiv:1706.03762", year: 2017, name: "Transformer", gist: "Attention is all you need" },
  {
    key: "arxiv:1810.04805",
    year: 2019,
    name: "BERT",
    gist: "Reading a sentence in both directions",
  },
  {
    key: "arxiv:2005.14165",
    year: 2020,
    name: "GPT-3",
    gist: "Learning a task from a few examples",
  },
  {
    key: "arxiv:2010.11929",
    year: 2021,
    name: "Vision Transformer",
    gist: "An image read as a row of patches",
  },
  { key: "arxiv:2106.09685", year: 2022, name: "LoRA", gist: "Tuning a large model cheaply" },
] as const;

/** [citing, cited] */
const CITES: readonly (readonly [number, number])[] = [
  [1, 0],
  [2, 1],
  [4, 1],
  [4, 2],
  [4, 3],
  [5, 0],
  [6, 5],
  [7, 3],
  [7, 4],
  [7, 5],
  [7, 6],
  [8, 5],
  [8, 6],
];

const ROW = 46;
const WIDTH = 84;
const DOT = WIDTH - 7;
const y = (i: number) => i * ROW + ROW / 2;

function arc(a: number, b: number): string {
  const reach = 12 + (a - b - 1) * 16;
  const x = DOT - reach * 1.33;
  return `M${DOT} ${y(b)}C${x} ${y(b)} ${x} ${y(a)} ${DOT} ${y(a)}`;
}

export function Lineage() {
  const [at, setAt] = useState<number | null>(null);
  const linked = new Set(at === null ? [] : CITES.filter((c) => c.includes(at)).flat());
  return (
    <section aria-labelledby="lineage" className="min-w-0">
      <h2 id="lineage" className="smallcaps text-ink">
        How one idea led to the next
      </h2>
      <div className="relative mt-3">
        <svg
          width={WIDTH}
          height={PAPERS.length * ROW}
          className="absolute top-0 left-0 max-[22rem]:hidden"
          aria-hidden="true"
        >
          {CITES.map(([a, b], i) => {
            const on = at === a || at === b;
            return (
              <path
                key={`${a}-${b}`}
                d={arc(a, b)}
                pathLength={1}
                fill="none"
                className={`lineage-arc ${on ? "stroke-accent" : at === null ? "stroke-ink-faint/60" : "stroke-rule"}`}
                strokeWidth={on ? 2 : 1.25}
                style={{ "--i": i } as CSSProperties}
              />
            );
          })}
          {PAPERS.map((p, i) => (
            <circle
              key={p.key}
              cx={DOT}
              cy={y(i)}
              r={at === i ? 5.5 : 4}
              className={at === i || linked.has(i) ? "fill-accent" : "fill-ink"}
            />
          ))}
        </svg>
        <ol onPointerLeave={() => setAt(null)}>
          {PAPERS.map((p, i) => (
            <li key={p.key} style={{ height: ROW }}>
              <Link
                to="/p/$"
                params={{ _splat: p.key }}
                onPointerEnter={() => setAt(i)}
                onFocus={() => setAt(i)}
                onBlur={() => setAt(null)}
                className={`group flex h-full items-center gap-3 pl-[90px] max-[22rem]:pl-0 transition-colors ${
                  at === null || at === i || linked.has(i) ? "text-ink" : "text-ink-faint"
                }`}
              >
                <span className="font-mono text-xs text-ink-faint tabular-nums">{p.year}</span>
                <span className="min-w-0 leading-tight">
                  <span className="display block text-[1.0625rem] font-medium underline-offset-4 group-hover:text-accent-deep group-hover:underline">
                    {p.name}
                  </span>
                  <span className="block truncate text-xs text-ink-soft">{p.gist}</span>
                </span>
              </Link>
            </li>
          ))}
        </ol>
      </div>
      <p className="mt-3 max-w-[44ch] text-xs leading-relaxed text-ink-faint">
        Each arc is a citation recorded in the index. Open any paper for its own citation map.
      </p>
    </section>
  );
}
