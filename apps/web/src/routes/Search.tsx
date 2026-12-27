import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate, useSearch } from "@tanstack/react-router";
import {
  type FormEvent,
  type ReactNode,
  useDeferredValue,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";
import { CloseIcon } from "../components/icons.js";
import { ReorderableList } from "../components/ReorderableList.js";
import { ResultItem } from "../components/ResultItem.js";
import { useIndexClient, useSearchApi } from "../context.js";
import { displayOrder } from "../lib/display-order.js";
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
import { type SearchResult, searchQuery } from "../lib/search-query.js";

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
            fields={fields}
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
  fields,
}: {
  state: SearchState;
  result: SearchResult;
  /** The cross-encoder's order for the first page, once it has arrived. */
  refined: Refined | null;
  stale: boolean;
  fields: readonly string[];
}) {
  const { response, terms } = result;
  const hits = displayOrder(result.hits, refined, state);
  const leftOut = result.hits.filter((h) => h.excluded).length;
  const notes = degradedNotes(response.degraded, response.partial);
  if (leftOut > 0) {
    notes.push(
      leftOut === 1
        ? "1 paper on this page mentions a term you excluded and is not shown."
        : `${leftOut} papers on this page mention a term you excluded and are not shown.`,
    );
  }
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
        <SortSelect state={state} />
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

      <ActiveFilters state={state} fields={fields} />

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

      {response.deep_search === true && (
        <p className="mt-10 max-w-xl border-t border-rule pt-5 text-sm text-ink-soft">
          Need everything on this question?{" "}
          <Link to="/deep" search={{ q: state.q }} className="link">
            Try Deep Search
          </Link>
          . It searches several wordings, follows citations and reads the abstracts.
        </p>
      )}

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

/** Beside the results, where the order shows. */
function SortSelect({ state }: { state: SearchState }) {
  const update = useUpdate();
  const id = useId();
  return (
    <div className="order-last flex items-center gap-2 text-sm">
      <label htmlFor={id} className="text-ink-faint">
        Sort by
      </label>
      <select
        id={id}
        value={state.sort ?? "relevance"}
        onChange={(e) => update({ sort: e.target.value })}
        className="line-field min-h-8 border-b border-ink/70 bg-transparent font-medium focus:border-accent"
      >
        {Object.entries(SORT_LABELS).map(([v, l]) => (
          <option key={v} value={v}>
            {l}
          </option>
        ))}
      </select>
    </div>
  );
}

const NO_FILTERS = {
  year_min: undefined,
  year_max: undefined,
  field: undefined,
  oa: undefined,
  type: undefined,
};

/** The filters in force, each with its own way out: on a phone the panel itself is folded. */
function ActiveFilters({ state, fields }: { state: SearchState; fields: readonly string[] }) {
  const update = useUpdate();
  const { year_min: from, year_max: to } = state;
  const active: { label: string; off: Partial<Record<keyof SearchState, unknown>> }[] = [];
  if (from !== undefined || to !== undefined) {
    active.push({
      label:
        from === undefined ? `Up to ${to}` : to === undefined ? `Since ${from}` : `${from}–${to}`,
      off: { year_min: undefined, year_max: undefined },
    });
  }
  for (const f of state.field ?? []) {
    active.push({
      label: fields[f] || `Field ${f}`,
      off: { field: (state.field ?? []).filter((x) => x !== f) },
    });
  }
  if (state.oa) active.push({ label: "Open access", off: { oa: undefined } });
  if (state.type) active.push({ label: TYPE_LABELS[state.type], off: { type: undefined } });
  if (active.length === 0) return null;
  return (
    <fieldset className="mt-4 flex flex-wrap items-center gap-2 text-sm">
      <legend className="sr-only">Filters in use</legend>
      {active.map((a) => (
        <button
          key={a.label}
          type="button"
          onClick={() => update(a.off)}
          className="inline-flex min-h-8 cursor-pointer items-center gap-1.5 border border-ink/60 bg-card px-2.5 hover:border-accent hover:text-accent-deep"
        >
          <span className="sr-only">Remove filter: </span>
          {a.label}
          <CloseIcon size={12} />
        </button>
      ))}
      {active.length > 1 && (
        <button
          type="button"
          onClick={() => update(NO_FILTERS)}
          className="link min-h-8 cursor-pointer px-1"
        >
          Clear all
        </button>
      )}
    </fieldset>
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
    (state.type ? 1 : 0);

  return (
    <aside aria-label="Refine results" className="text-sm lg:sticky lg:top-6 lg:self-start">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen((o) => !o)}
        className="smallcaps flex min-h-10 w-full items-center justify-between border-y border-ink/70 text-ink lg:hidden"
      >
        <span>Filters{active > 0 && <span className="ml-2 text-accent">{active} on</span>}</span>
        <span aria-hidden="true">{open ? "−" : "+"}</span>
      </button>
      <div id={panelId} className={`space-y-7 pt-5 lg:block lg:pt-0 ${open ? "block" : "hidden"}`}>
        <YearFilter state={state} years={facets?.year ?? []} />

        {(fieldRows.size > 1 || selected.size > 0) && (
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
            className="block w-full border-b border-ink/70 bg-transparent py-1.5 line-field focus:border-accent"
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
          className="w-0 flex-1 border-b border-ink/70 bg-transparent py-1 font-mono line-field focus:border-accent"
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
          className="w-0 flex-1 border-b border-ink/70 bg-transparent py-1 font-mono line-field focus:border-accent"
        />
        <button type="submit" className="smallcaps min-h-6 px-1 hover:text-accent">
          Apply
        </button>
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 text-xs text-ink-soft">
        {[2, 5].map((n) => {
          const since = new Date().getUTCFullYear() - n;
          return (
            <button
              key={n}
              type="button"
              onClick={() => update({ year_min: since, year_max: undefined })}
              className="link min-h-6 cursor-pointer"
            >
              Since {since}
            </button>
          );
        })}
        {active && (
          <button
            type="button"
            onClick={() => update({ year_min: undefined, year_max: undefined })}
            className="link min-h-6 cursor-pointer"
          >
            Any year
          </button>
        )}
      </div>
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
