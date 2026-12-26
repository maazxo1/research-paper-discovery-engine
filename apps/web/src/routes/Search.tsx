import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate, useSearch } from "@tanstack/react-router";
import {
  type CSSProperties,
  type FormEvent,
  memo,
  type ReactNode,
  useDeferredValue,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";
import { CitationRule } from "../components/CitationRule.js";
import { ReorderableList } from "../components/ReorderableList.js";
import { useIndexClient, useSearchApi } from "../context.js";
import { displayOrder } from "../lib/display-order.js";
import { highlight } from "../lib/highlight.js";
import { indexQuery } from "../lib/index-client.js";
import { type Refined, refineQuery, rerankItems } from "../lib/rerank.js";
import {
  degradedNotes,
  MAX_PAGE,
  type PaperType,
  SearchError,
  type SearchState,
  type Sort,
  validateSearchState,
  YEAR_MAX,
  YEAR_MIN,
} from "../lib/search-api.js";
import { type Hit, type SearchResult, searchQuery } from "../lib/search-query.js";

const SORT_LABELS: Record<Sort, string> = {
  relevance: "Best match",
  citations: "Most cited",
  recent: "Newest",
  influential_now: "Influential now",
  seminal: "Seminal",
};
const TYPE_LABELS: Record<PaperType, string> = {
  article: "Journal articles",
  preprint: "Preprints",
  proceedings: "Conference papers",
};

const stagger = (i: number) => ({ "--i": Math.min(i, 8) }) as CSSProperties;

/** Applies a change to the URL state; any change other than paging returns to page 1. */
function useUpdate() {
  const navigate = useNavigate();
  return (patch: Partial<Record<keyof SearchState, unknown>>) =>
    void navigate({
      to: "/search",
      search: (prev: Record<string, unknown>) =>
        validateSearchState({ ...prev, ...patch, page: "page" in patch ? patch.page : undefined }),
    });
}

export function SearchRoute() {
  const state = useSearch({ from: "/search" });
  const api = useSearchApi();
  const client = useIndexClient();
  const q = useQuery(searchQuery(api, client, state));
  // Results arrive in steps (keyword answer, then rows as card blocks land). Rendering them
  // from a deferred value lets React render each step interruptibly, yielding to the browser
  // instead of blocking the main thread for the whole list.
  const shown = useDeferredValue(q.data);
  const index = useQuery(indexQuery(client));
  const headingRef = useRef<HTMLHeadingElement>(null);
  // Refinement (doc 06 §6): once every row of the first page is on screen, send their titles
  // and snippets for a cross-encoder pass; the page reorders if a better order comes back.
  const complete = shown !== undefined && !shown.loading ? shown : undefined;
  const token = complete?.response.rerank_token;
  const items =
    complete !== undefined && token !== undefined
      ? rerankItems(complete.response.rerank_docs ?? [], complete.hits)
      : null;
  const refined = useQuery(refineQuery(token, items));

  useEffect(() => {
    document.title = state.q ? `${state.q} · RPDE search` : "Search · RPDE";
  }, [state.q]);

  // After paging, move focus (and the viewport) to the top of the results.
  const page = state.page ?? 1;
  const shownPage = useRef(page);
  useEffect(() => {
    if (shownPage.current === page) return;
    shownPage.current = page;
    headingRef.current?.focus();
  });

  if (state.q.trim() === "") return <EmptyQuery />;

  const fields = index.data?.manifest.features.fields ?? [];
  return (
    <div className="grid gap-x-12 gap-y-8 lg:grid-cols-[14rem_1fr]">
      <h1 ref={headingRef} tabIndex={-1} className="sr-only">
        Results for {state.q}
      </h1>
      <Filters state={state} result={shown} fields={fields} />
      <section aria-label="Results" className="min-w-0">
        {q.isError ? (
          <Failure error={q.error} />
        ) : shown === undefined ? (
          <ResultsSkeleton />
        ) : (
          <Results
            state={state}
            result={shown}
            refined={
              token !== undefined && shown.response.rerank_token === token
                ? (refined.data ?? null)
                : null
            }
            stale={q.isPlaceholderData && q.isFetching}
          />
        )}
      </section>
    </div>
  );
}

// ---- results --------------------------------------------------------------------------------

function Results({
  state,
  result,
  refined,
  stale,
}: {
  state: SearchState;
  result: SearchResult;
  /** The cross-encoder's order for the first page, once it has arrived. */
  refined: Refined | null;
  stale: boolean;
}) {
  const { response, terms } = result;
  const hits = displayOrder(result.hits, refined, state);
  const notes = degradedNotes(response.degraded, response.partial);
  const pages = Math.min(MAX_PAGE, Math.ceil(response.pool / response.size));
  const hasFilters =
    state.year_min !== undefined ||
    state.year_max !== undefined ||
    (state.field?.length ?? 0) > 0 ||
    state.oa === true ||
    state.type !== undefined;

  return (
    <div
      aria-busy={stale}
      className={stale ? "opacity-60 transition-opacity" : "transition-opacity"}
    >
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2 border-b border-ink pb-2">
        <p className="display text-2xl font-medium">
          {response.pool === 0 ? (
            "No papers found"
          ) : (
            <>
              {response.pool >= 200 ? "200+" : response.pool.toLocaleString("en")}{" "}
              <span className="text-ink-soft italic">
                {response.pool === 1 ? "paper" : "papers"}
              </span>
            </>
          )}
        </p>
        <output className="font-mono text-xs text-ink-faint" aria-live="polite">
          {refined !== null && (
            <span
              className="refined mr-3 text-accent-deep"
              title="Reordered by a second, closer reading of each result"
            >
              order refined
            </span>
          )}
          {response.pool > 0 && `page ${response.page} of ${pages}`}
        </output>
      </div>

      {(notes.length > 0 || response.query.warnings.length > 0 || result.missingCards) && (
        <ul className="mt-4 space-y-1 border-l-2 border-accent/60 pl-3 text-sm text-ink-soft">
          {notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
          {response.query.warnings.map((w) => (
            <li key={w}>
              <span className="smallcaps mr-2 text-ink-faint">Query</span>
              {w}
            </li>
          ))}
          {result.missingCards && <li>Details for some results could not be loaded.</li>}
        </ul>
      )}

      {hits.length === 0 ? (
        <div className="mt-10 max-w-xl text-ink-soft">
          <p>Nothing in the index matches every part of this search.</p>
          <ul className="mt-3 list-disc space-y-1 pl-5 text-sm">
            {hasFilters && <li>Remove a filter or widen the year range.</li>}
            <li>Use fewer or more general words.</li>
            <li>Check spelling, or drop quotes around a phrase.</li>
          </ul>
        </div>
      ) : (
        <ReorderableList
          className="mt-2 divide-y divide-rule/70"
          orderKey={hits.map((h) => h.doc).join(",")}
        >
          {hits.map((h, i) => (
            <ResultItem key={h.doc} hit={h} terms={terms} i={i} />
          ))}
        </ReorderableList>
      )}

      {pages > 1 && <Pager page={response.page} pages={pages} />}

      {state.explain && response.stats && (
        <p className="mt-8 font-mono text-[0.6875rem] leading-relaxed text-ink-faint">
          query class {response.query.class} · {response.stats.reads} index reads ·{" "}
          {(response.stats.bytes / 1024).toFixed(0)} KB · {response.stats.delta_rows_read} new-paper
          rows · index v{response.index_version}
          {response.query.terms.length > 0 && <> · terms {response.query.terms.join(" ")}</>}
        </p>
      )}
    </div>
  );
}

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
    termsKey(a.terms) === termsKey(b.terms)
  );
}

/** Rows re-render only when they change (see `sameRow`), not on every progressive update. */
const ResultItem = memo(function ResultItem({ hit, terms, i }: ResultItemProps) {
  if (hit.loading) return <LoadingItem hit={hit} i={i} />;
  const p = hit.paper;
  const title = p ? p.title || "Untitled" : "Details unavailable";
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
          {p?.venue && <span className="truncate">{p.venue}</span>}
          {p?.year && <span className="font-mono tracking-normal">{p.year}</span>}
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
        {hit.snippet && (
          <p className="mt-2 max-w-[72ch] text-[0.9375rem] leading-relaxed text-ink-soft">
            <Marked text={hit.snippet} terms={terms} />
          </p>
        )}
        {p?.openAccess && hit.key !== null && (
          <p className="mt-2 text-sm">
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
          </p>
        )}
        {hit.explain && <ExplainLine e={hit.explain} />}
      </div>
      {p && (
        <span className="col-start-2 mt-3 sm:col-start-3 sm:mt-0 sm:pt-6">
          <span className="sr-only">{p.cites} citations</span>
          <CitationRule cites={p.cites} />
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

function Pager({ page, pages }: { page: number; pages: number }) {
  const link = (p: number, label: ReactNode, rel?: string) => (
    <Link
      to="/search"
      search={(prev: Record<string, unknown>) => validateSearchState({ ...prev, page: p })}
      rel={rel}
      aria-current={p === page ? "page" : undefined}
      className={`inline-flex min-h-8 min-w-8 items-center justify-center px-2 font-mono text-sm ${
        p === page ? "border-b-2 border-accent text-ink" : "link text-ink-soft"
      }`}
    >
      {label}
    </Link>
  );
  return (
    <nav aria-label="Result pages" className="mt-10 flex flex-wrap items-center gap-1">
      {page > 1 && link(page - 1, "← Previous", "prev")}
      {Array.from({ length: pages }, (_, i) => i + 1).map((p) => (
        <span key={p}>{link(p, p)}</span>
      ))}
      {page < pages && link(page + 1, "Next →", "next")}
    </nav>
  );
}

// ---- filters --------------------------------------------------------------------------------

function Filters({
  state,
  result,
  fields,
}: {
  state: SearchState;
  result: SearchResult | undefined;
  fields: readonly string[];
}) {
  const update = useUpdate();
  const sortId = useId();
  const typeId = useId();
  const facets = result?.response.facets;
  // Selected fields stay listed even when the current pool has none of them.
  const fieldRows = new Map<number, number>(facets?.field.map(([f, n]) => [f, n]) ?? []);
  for (const f of state.field ?? []) if (!fieldRows.has(f)) fieldRows.set(f, 0);
  const selected = new Set(state.field ?? []);
  // Phones: the panel folds behind a button so the first result is on the first screen.
  const [open, setOpen] = useState(false);
  const panelId = useId();
  const active =
    (state.field?.length ?? 0) +
    (state.year_min !== undefined || state.year_max !== undefined ? 1 : 0) +
    (state.oa ? 1 : 0) +
    (state.type ? 1 : 0) +
    (state.sort ? 1 : 0);

  return (
    <aside aria-label="Refine results" className="text-sm lg:sticky lg:top-6 lg:self-start">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen((o) => !o)}
        className="smallcaps flex min-h-10 w-full items-center justify-between border-y border-ink/70 text-ink lg:hidden"
      >
        <span>Refine{active > 0 && <span className="ml-2 text-accent">{active} on</span>}</span>
        <span aria-hidden="true">{open ? "−" : "+"}</span>
      </button>
      <div id={panelId} className={`space-y-7 pt-5 lg:block lg:pt-0 ${open ? "block" : "hidden"}`}>
        <div>
          <label htmlFor={sortId} className="smallcaps text-ink-faint">
            Sort
          </label>
          <select
            id={sortId}
            value={state.sort ?? "relevance"}
            onChange={(e) => update({ sort: e.target.value })}
            className="mt-1 block w-full border-b border-ink/70 bg-transparent py-1.5 outline-none focus:border-accent"
          >
            {Object.entries(SORT_LABELS).map(([v, l]) => (
              <option key={v} value={v}>
                {l}
              </option>
            ))}
          </select>
        </div>

        <YearFilter state={state} years={facets?.year ?? []} />

        {fieldRows.size > 0 && (
          <fieldset>
            <legend className="smallcaps text-ink-faint">
              Field{" "}
              <span className="font-normal normal-case tracking-normal">· in top results</span>
            </legend>
            <ul className="mt-2 space-y-1">
              {[...fieldRows].slice(0, 8).map(([f, n]) => (
                <li key={f}>
                  <label className="flex min-h-6 cursor-pointer items-baseline gap-2">
                    <input
                      type="checkbox"
                      checked={selected.has(f)}
                      onChange={(e) => {
                        const next = new Set(selected);
                        if (e.target.checked) next.add(f);
                        else next.delete(f);
                        update({ field: [...next] });
                      }}
                      className="accent-accent"
                    />
                    <span className="min-w-0 flex-1 leading-snug">{fields[f] || `Field ${f}`}</span>
                    <span className="font-mono text-xs text-ink-faint tabular-nums">{n}</span>
                  </label>
                </li>
              ))}
            </ul>
          </fieldset>
        )}

        <fieldset className="space-y-2">
          <legend className="smallcaps text-ink-faint">Access and type</legend>
          <label className="flex min-h-6 cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              checked={state.oa === true}
              onChange={(e) => update({ oa: e.target.checked || undefined })}
              className="accent-accent"
            />
            Open access only
          </label>
          <label htmlFor={typeId} className="sr-only">
            Publication type
          </label>
          <select
            id={typeId}
            value={state.type ?? ""}
            onChange={(e) => update({ type: e.target.value || undefined })}
            className="block w-full border-b border-ink/70 bg-transparent py-1.5 outline-none focus:border-accent"
          >
            <option value="">All publication types</option>
            {Object.entries(TYPE_LABELS).map(([v, l]) => (
              <option key={v} value={v}>
                {l}
              </option>
            ))}
          </select>
        </fieldset>

        <label className="flex min-h-6 cursor-pointer items-center gap-2 border-t border-rule pt-4 text-ink-soft">
          <input
            type="checkbox"
            checked={state.explain === true}
            onChange={(e) => update({ explain: e.target.checked || undefined })}
            className="accent-accent"
          />
          Show ranking details
        </label>
      </div>
    </aside>
  );
}

function YearFilter({
  state,
  years,
}: {
  state: SearchState;
  years: readonly (readonly [number, number])[];
}) {
  const update = useUpdate();
  const minId = useId();
  const maxId = useId();
  const submit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const data = new FormData(e.currentTarget);
    update({
      year_min: data.get("year_min") || undefined,
      year_max: data.get("year_max") || undefined,
    });
  };
  const active = state.year_min !== undefined || state.year_max !== undefined;
  return (
    <form onSubmit={submit} aria-label="Year range">
      <p className="smallcaps text-ink-faint">Year</p>
      <YearStrip years={years} />
      <div className="mt-2 flex items-end gap-2">
        <label htmlFor={minId} className="sr-only">
          From year
        </label>
        <input
          key={`min-${state.year_min ?? ""}`}
          id={minId}
          name="year_min"
          type="number"
          inputMode="numeric"
          min={YEAR_MIN}
          max={YEAR_MAX}
          placeholder="from"
          defaultValue={state.year_min}
          className="w-0 flex-1 border-b border-ink/70 bg-transparent py-1 font-mono outline-none focus:border-accent"
        />
        <span aria-hidden="true" className="text-ink-faint">
          –
        </span>
        <label htmlFor={maxId} className="sr-only">
          To year
        </label>
        <input
          key={`max-${state.year_max ?? ""}`}
          id={maxId}
          name="year_max"
          type="number"
          inputMode="numeric"
          min={YEAR_MIN}
          max={YEAR_MAX}
          placeholder="to"
          defaultValue={state.year_max}
          className="w-0 flex-1 border-b border-ink/70 bg-transparent py-1 font-mono outline-none focus:border-accent"
        />
        <button type="submit" className="smallcaps min-h-6 px-1 hover:text-accent">
          Apply
        </button>
      </div>
      {active && (
        <button
          type="button"
          onClick={() => update({ year_min: undefined, year_max: undefined })}
          className="link mt-2 min-h-6 text-xs text-ink-faint"
        >
          Any year
        </button>
      )}
    </form>
  );
}

/** A tiny histogram of the top results' years: where in time this topic lives. */
function YearStrip({ years }: { years: readonly (readonly [number, number])[] }) {
  if (years.length < 2) return null;
  const sorted = [...years].sort((a, b) => a[0] - b[0]);
  const lo = sorted[0]?.[0] ?? 0;
  const hi = sorted.at(-1)?.[0] ?? 0;
  const span = Math.min(40, hi - lo + 1);
  const from = hi - span + 1;
  const counts = new Map(sorted);
  const max = Math.max(...sorted.filter(([y]) => y >= from).map(([, n]) => n), 1);
  return (
    <div className="mt-2" aria-hidden="true">
      <div className="flex h-8 items-end gap-px">
        {Array.from({ length: span }, (_, i) => from + i).map((y) => (
          <span
            key={y}
            title={`${y}: ${counts.get(y) ?? 0}`}
            className="flex-1 bg-accent/70"
            style={{
              height: `${Math.max(counts.has(y) ? 8 : 0, ((counts.get(y) ?? 0) / max) * 100)}%`,
            }}
          />
        ))}
      </div>
      <div className="mt-0.5 flex justify-between font-mono text-[0.625rem] text-ink-faint">
        <span>{from}</span>
        <span>{hi}</span>
      </div>
    </div>
  );
}

// ---- states ---------------------------------------------------------------------------------

function ResultsSkeleton() {
  return (
    <div aria-busy="true">
      <output className="sr-only">Searching…</output>
      <div className="shimmer h-8 w-40" />
      {[0, 1, 2, 3, 4].map((i) => (
        <div key={i} className="grid grid-cols-[2.75rem_1fr] gap-3 border-b border-rule/70 py-5">
          <div />
          <div className="space-y-2">
            <div className="shimmer h-3 w-32" />
            <div className="shimmer h-6 w-10/12" />
            <div className="shimmer h-4 w-1/2" />
            <div className="shimmer h-4" />
          </div>
        </div>
      ))}
    </div>
  );
}

function Failure({ error }: { error: Error }) {
  const message =
    error instanceof SearchError
      ? error.friendly
      : "The search could not be completed. Check your connection and try again.";
  return (
    <div role="alert" className="max-w-xl">
      <p className="smallcaps text-warn">Search failed</p>
      <p className="display mt-3 text-3xl font-medium">{message}</p>
    </div>
  );
}

function EmptyQuery() {
  return (
    <section className="max-w-2xl">
      <h1 className="display text-4xl font-medium">What are you looking for?</h1>
      <p className="mt-4 text-ink-soft">
        Type a topic, a title, or an author in the box above.{" "}
        <Link to="/" className="link">
          See examples
        </Link>
        .
      </p>
    </section>
  );
}
