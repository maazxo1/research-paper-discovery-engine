/** One row of a result list, shared by the search page and Deep Search. */
import { Link } from "@tanstack/react-router";
import { type CSSProperties, memo } from "react";
import { displayTitle, displayVenue } from "../lib/display-text.js";
import { highlight } from "../lib/highlight.js";
import { infoOfSummary } from "../lib/library/use-library.js";
import type { Hit } from "../lib/search-query.js";
import { CitationRule } from "./CitationRule.js";
import { SaveButton } from "./SaveButton.js";

const stagger = (i: number) => ({ "--i": Math.min(i, 8) }) as CSSProperties;

function Marked({ text, terms }: { text: string; terms: ReadonlySet<string> }) {
  return (
    <>
      {highlight(text, terms).map((s, i) =>
        s.hit ? (
          // biome-ignore lint/suspicious/noArrayIndexKey: segments are positional and static
          <mark key={i} className="hl">
            {s.text}
          </mark>
        ) : (
          // biome-ignore lint/suspicious/noArrayIndexKey: segments are positional and static
          <span key={i}>{s.text}</span>
        ),
      )}
    </>
  );
}

/** A result whose card block is still on its way: same layout, no content yet. */
function LoadingItem({ hit, i }: { hit: Hit; i: number }) {
  return (
    <li
      className="result-row rise grid grid-cols-[2.25rem_1fr] gap-x-3 py-5 sm:grid-cols-[2.75rem_1fr_auto]"
      style={stagger(i)}
      data-flip-key={hit.doc}
      aria-busy="true"
    >
      <span
        className="display pt-0.5 text-right text-xl text-ink-faint tabular-nums"
        aria-hidden="true"
      >
        {hit.rank}
      </span>
      <div className="min-w-0 space-y-2 pt-1">
        <span className="sr-only">Result {hit.rank} is loading</span>
        <div className="shimmer h-3 w-32" />
        <div className="shimmer h-5 w-11/12" />
        <div className="shimmer h-3 w-1/2" />
        <div className="shimmer h-10 w-full" />
      </div>
    </li>
  );
}

interface ResultItemProps {
  readonly hit: Hit;
  readonly terms: ReadonlySet<string>;
  readonly i: number;
  /** Deep Search: how well the paper matches, in words, and why. */
  readonly grade?: string | undefined;
  readonly reason?: string | null | undefined;
}

const termsKey = (t: ReadonlySet<string>) => [...t].join(" ");

/**
 * Whether a row would render the same. Each progressive update builds new hit objects, so
 * identity says nothing; within one index version a doc's card never changes, so a row
 * changes only when its rank, loading state, key, link, explain data or the query terms do.
 */
function sameRow(a: ResultItemProps, b: ResultItemProps): boolean {
  return (
    a.i === b.i &&
    a.hit.doc === b.hit.doc &&
    a.hit.rank === b.hit.rank &&
    a.hit.loading === b.hit.loading &&
    a.hit.key === b.hit.key &&
    a.hit.url === b.hit.url &&
    (a.hit.paper === null) === (b.hit.paper === null) &&
    a.hit.explain === b.hit.explain &&
    a.grade === b.grade &&
    a.reason === b.reason &&
    termsKey(a.terms) === termsKey(b.terms)
  );
}

/** Rows re-render only when they change (see `sameRow`), not on every progressive update. */
export const ResultItem = memo(function ResultItem({
  hit,
  terms,
  i,
  grade,
  reason,
}: ResultItemProps) {
  if (hit.loading) return <LoadingItem hit={hit} i={i} />;
  const p = hit.paper;
  const title = p ? displayTitle(p.title) : "Details unavailable";
  const heading = <Marked text={title} terms={terms} />;
  return (
    <li
      className="result-row rise grid grid-cols-[2.25rem_1fr] gap-x-3 py-5 sm:grid-cols-[2.75rem_1fr_auto]"
      style={stagger(i)}
      data-flip-key={hit.doc}
    >
      <span
        className="display pt-0.5 text-right text-xl text-ink-faint tabular-nums"
        aria-hidden="true"
      >
        {hit.rank}
      </span>
      <div className="min-w-0">
        <p className="smallcaps flex flex-wrap gap-x-3 gap-y-1 text-ink-faint">
          {grade && <span className="text-accent-deep">{grade}</span>}
          {p?.venue && <span className="truncate">{displayVenue(p.venue)}</span>}
          {p?.year && <span className="font-mono font-medium tracking-normal">{p.year}</span>}
          {p?.openAccess && <span className="text-accent">Open access</span>}
          {p?.preprint && <span>Preprint</span>}
          {hit.isNew && <span className="text-accent-deep">New this week</span>}
        </p>
        <h2 className="display mt-1 text-[1.25rem] leading-snug font-medium text-balance">
          {hit.key !== null ? (
            <Link
              to="/p/$"
              params={{ _splat: hit.key }}
              className="decoration-rule underline-offset-4 hover:text-accent-deep hover:underline"
            >
              <span className="sr-only">{hit.rank}. </span>
              {heading}
            </Link>
          ) : hit.url !== null ? (
            <a
              href={hit.url}
              className="decoration-rule underline-offset-4 hover:text-accent-deep hover:underline"
            >
              <span className="sr-only">{hit.rank}. </span>
              {heading}
              <span className="ml-1 text-base text-ink-faint" aria-hidden="true">
                ↗
              </span>
              <span className="sr-only"> (opens the source site)</span>
            </a>
          ) : (
            heading
          )}
        </h2>
        {p && (
          <p className="mt-1 truncate text-sm text-ink-soft">
            {p.authors.length === 0
              ? "Unknown authors"
              : `${p.authors.slice(0, 3).join(", ")}${p.nAuthors > 3 ? ` +${p.nAuthors - 3}` : ""}`}
            {p.retracted && <strong className="smallcaps ml-3 text-warn">Retracted</strong>}
          </p>
        )}
        {reason && (
          <p className="mt-2 max-w-[72ch] border-l-2 border-accent/60 pl-3 text-[0.9375rem] leading-relaxed">
            <span className="sr-only">Why it matches: </span>
            {reason}
          </p>
        )}
        {hit.snippet && (
          <p className="mt-2 max-w-[72ch] text-[0.9375rem] leading-relaxed text-ink-soft">
            <Marked text={hit.snippet} terms={terms} />
          </p>
        )}
        {p && hit.key !== null && (
          <p className="mt-2 flex flex-wrap items-center gap-x-5 text-sm">
            <SaveButton paperKey={hit.key} info={() => infoOfSummary(p)} />
            {p.openAccess && (
              <Link
                to="/read/$"
                params={{ _splat: hit.key }}
                className="link inline-flex min-h-6 items-center"
              >
                Read free
                <span className="sr-only">: {title}</span>
                <span className="ml-1" aria-hidden="true">
                  ↗
                </span>
              </Link>
            )}
          </p>
        )}
        {hit.explain && <ExplainLine e={hit.explain} />}
      </div>
      {p && (
        <span className="col-start-2 mt-3 sm:col-start-3 sm:mt-0 sm:pt-6">
          <span className="sr-only">{p.cites} citations</span>
          <CitationRule cites={p.cites} label />
        </span>
      )}
    </li>
  );
}, sameRow);

function ExplainLine({ e }: { e: NonNullable<Hit["explain"]> }) {
  const rank = (label: string, r: number | null) => (
    <span className={r === null ? "text-ink-faint/60" : ""}>
      {label} {r === null ? "–" : `#${r}`}
    </span>
  );
  return (
    <p className="mt-2 flex flex-wrap gap-x-4 font-mono text-[0.6875rem] text-ink-faint">
      {e.pinned && <span className="text-accent">identifier match</span>}
      {rank("keyword", e.lex_rank)}
      {rank("meaning", e.dense_rank)}
      {e.delta_rank !== null && rank("new", e.delta_rank)}
      <span>rrf {e.rrf.toFixed(4)}</span>
    </p>
  );
}
