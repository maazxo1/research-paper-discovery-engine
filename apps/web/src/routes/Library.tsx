/** The visitor's saved papers: collections, notes, export and suggestions (ADR-057). */
import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate, useSearch } from "@tanstack/react-router";
import { type FormEvent, useEffect, useState } from "react";
import { CitationRule } from "../components/CitationRule.js";
import { SaveButton } from "../components/SaveButton.js";
import { useIndexClient } from "../context.js";
import { displayTitle, displayVenue } from "../lib/display-text.js";
import { toBibtex, toRis } from "../lib/library/export.js";
import {
  addCollection,
  type Change,
  type Collection,
  collectionsByName,
  type Library,
  LibraryError,
  MAX_NAME,
  MAX_NOTE,
  removeCollection,
  removePaper,
  renameCollection,
  restorePaper,
  type SavedPaper,
  savedPapers,
  setInCollection,
  setNote,
} from "../lib/library/library.js";
import type { LibraryStore } from "../lib/library/store.js";
import { SEEDS, suggestPapers } from "../lib/library/suggest.js";
import {
  completePaper,
  infoOfSummary,
  useLibrary,
  useLibraryStore,
} from "../lib/library/use-library.js";

type Update = (change: (lib: Library, now: number) => Change) => Promise<boolean>;

/** Papers whose details an export reads at the same time. */
const EXPORT_READS = 4;

export function LibraryRoute() {
  const store = useLibraryStore();
  const { library, ready, persistent } = useLibrary((s) => s);
  const { c } = useSearch({ strict: false }) as { c?: string };
  const navigate = useNavigate();
  const [problem, setProblem] = useState<string | null>(null);
  const [removed, setRemoved] = useState<SavedPaper | null>(null);
  useEffect(() => {
    document.title = "Library · RPDE";
  }, []);

  /** Applies a change; what the library refuses is shown on the page. */
  const update: Update = async (change) => {
    setProblem(null);
    try {
      await store.update(change);
      return true;
    } catch (e) {
      if (!(e instanceof LibraryError)) throw e;
      setProblem(e.message);
      return false;
    }
  };

  if (!ready) {
    return (
      <div aria-busy="true" className="space-y-4">
        <output className="sr-only">Opening your library…</output>
        <div className="shimmer h-12 w-64" />
        <div className="shimmer h-24" />
      </div>
    );
  }
  const collections = collectionsByName(library);
  const current = collections.find((x) => x.id === c);
  const all = savedPapers(library);
  const papers = current === undefined ? all : savedPapers(library, current.id);
  const remove = async (p: SavedPaper) => {
    if (await update((lib, now) => removePaper(lib, p.key, now))) setRemoved(p);
  };

  return (
    <>
      <header className="flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
        <div>
          <h1 className="display text-4xl font-medium tracking-tight sm:text-5xl">Your library</h1>
          <p className="mt-3 max-w-[60ch] text-sm leading-relaxed text-ink-soft">
            {persistent
              ? "Kept in this browser only: nobody else sees it, and clearing the browser's data deletes it. Export a copy of what matters."
              : "This browser does not let the site store anything. Papers saved now are gone when you close the tab."}
          </p>
        </div>
        {papers.length > 0 && <ExportButtons papers={papers} store={store} />}
      </header>

      <div aria-live="polite" className="mt-4 min-h-6 text-sm">
        {problem && <p className="text-warn">{problem}</p>}
        {removed && !problem && (
          <p className="flex flex-wrap items-center gap-x-3">
            Removed “{displayTitle(removed.info.title)}”.
            <button
              type="button"
              className="link min-h-6 cursor-pointer font-medium"
              onClick={() => {
                const was = removed;
                setRemoved(null);
                void update((lib, now) => restorePaper(lib, was, now));
              }}
            >
              Undo
            </button>
          </p>
        )}
      </div>

      <div className="mt-6 grid gap-x-12 gap-y-10 lg:grid-cols-[13rem_1fr]">
        <Collections
          collections={collections}
          current={current}
          count={(id) => (id === undefined ? all : savedPapers(library, id)).length}
          update={update}
          onOpen={(id) =>
            void navigate({ to: "/library", search: id === undefined ? {} : { c: id } })
          }
        />
        <div className="min-w-0">
          <h2 className="display border-b border-ink pb-2 text-2xl font-medium">
            {current?.name ?? "All papers"}
          </h2>
          {papers.length === 0 ? (
            <p className="mt-6 max-w-[60ch] leading-relaxed text-ink-soft">
              {current === undefined
                ? "Nothing saved yet. Use “Save” on a search result or a paper's page, and it appears here."
                : "No papers in this collection yet. Add them from “All papers”."}
            </p>
          ) : (
            <ol className="divide-y divide-rule/70">
              {papers.map((p) => (
                <PaperRow
                  key={p.key}
                  paper={p}
                  collections={collections}
                  update={update}
                  onRemove={() => void remove(p)}
                />
              ))}
            </ol>
          )}
          {all.length > 0 && current === undefined && <Suggestions all={all} />}
        </div>
      </div>
    </>
  );
}

function Collections({
  collections,
  current,
  count,
  update,
  onOpen,
}: {
  collections: readonly Collection[];
  current: Collection | undefined;
  count: (id?: string) => number;
  update: Update;
  onOpen: (id?: string) => void;
}) {
  const [name, setName] = useState("");
  const add = async (e: FormEvent) => {
    e.preventDefault();
    const id = crypto.randomUUID();
    if (await update((lib, now) => addCollection(lib, id, name, now))) {
      setName("");
      onOpen(id);
    }
  };
  const item = (id: string | undefined, label: string) => (
    <li key={id ?? "all"}>
      <Link
        to="/library"
        search={id === undefined ? {} : { c: id }}
        aria-current={current?.id === id ? "page" : undefined}
        className={`flex min-h-8 items-baseline justify-between gap-3 py-1 ${current?.id === id ? "font-semibold text-accent-deep" : "hover:text-accent-deep"}`}
      >
        <span className="min-w-0 break-words">{label}</span>
        <span className="font-mono text-xs text-ink-faint">{count(id)}</span>
      </Link>
    </li>
  );
  return (
    <nav aria-label="Collections" className="min-w-0 text-sm">
      <ul className="border-t border-ink pt-3">
        {item(undefined, "All papers")}
        {collections.map((c) => item(c.id, c.name))}
      </ul>
      <form onSubmit={(e) => void add(e)} className="mt-4 flex gap-2">
        <label className="min-w-0 flex-1">
          <span className="sr-only">New collection</span>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            maxLength={MAX_NAME}
            placeholder="New collection"
            className="min-h-9 w-full border border-rule bg-card px-2 placeholder:text-ink-faint"
          />
        </label>
        <button
          type="submit"
          className="min-h-9 cursor-pointer border border-ink px-3 font-medium hover:bg-card"
        >
          Add
        </button>
      </form>
      {current && (
        <EditCollection
          key={current.id}
          collection={current}
          update={update}
          onRemoved={() => onOpen()}
        />
      )}
    </nav>
  );
}

function EditCollection({
  collection,
  update,
  onRemoved,
}: {
  collection: Collection;
  update: Update;
  onRemoved: () => void;
}) {
  const [name, setName] = useState(collection.name);
  return (
    <details className="mt-4">
      <summary className="link min-h-6 cursor-pointer">Edit “{collection.name}”</summary>
      <form
        className="mt-3 space-y-3"
        onSubmit={(e) => {
          e.preventDefault();
          void update((lib, now) => renameCollection(lib, collection.id, name, now));
        }}
      >
        <label className="block">
          <span className="smallcaps text-ink-faint">Name</span>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            maxLength={MAX_NAME}
            className="mt-1 min-h-9 w-full border border-rule bg-card px-2"
          />
        </label>
        <div className="flex flex-wrap gap-x-4">
          <button type="submit" className="link min-h-6 cursor-pointer font-medium">
            Rename
          </button>
          <button
            type="button"
            className="min-h-6 cursor-pointer text-warn underline underline-offset-4"
            onClick={() =>
              void update((lib, now) => removeCollection(lib, collection.id, now)).then(
                (ok) => ok && onRemoved(),
              )
            }
          >
            Delete collection
          </button>
        </div>
        <p className="text-xs text-ink-faint">Its papers stay in your library.</p>
      </form>
    </details>
  );
}

function authorsLine({ authors, nAuthors }: SavedPaper["info"]): string {
  if (authors.length === 0) return "Unknown authors";
  const shown = authors.slice(0, 3);
  return `${shown.join(", ")}${nAuthors > shown.length ? ` +${nAuthors - shown.length}` : ""}`;
}

function PaperRow({
  paper: p,
  collections,
  update,
  onRemove,
}: {
  paper: SavedPaper;
  collections: readonly Collection[];
  update: Update;
  onRemove: () => void;
}) {
  const title = displayTitle(p.info.title);
  return (
    <li className="py-5">
      <p className="smallcaps flex flex-wrap gap-x-3 text-ink-faint">
        {p.info.venue && <span>{displayVenue(p.info.venue)}</span>}
        {p.info.year && (
          <span className="font-mono font-medium tracking-normal">{p.info.year}</span>
        )}
        {p.info.openAccess && <span className="text-accent">Open access</span>}
        {p.info.retracted && <strong className="text-warn">Retracted</strong>}
      </p>
      <h3 className="display mt-1 text-[1.25rem] leading-snug font-medium text-balance">
        <Link
          to="/p/$"
          params={{ _splat: p.key }}
          className="decoration-rule underline-offset-4 hover:text-accent-deep hover:underline"
        >
          {title}
        </Link>
      </h3>
      <p className="mt-1 text-sm text-ink-soft">{authorsLine(p.info)}</p>
      <Note key={`${p.key} ${p.note}`} paper={p} update={update} />
      <div className="mt-2 flex flex-wrap items-baseline gap-x-5 gap-y-2 text-sm">
        {collections.length > 0 && (
          <details>
            <summary className="link min-h-6 cursor-pointer">
              Collections
              <span className="sr-only"> of {title}</span>
              {p.collections.length > 0 && (
                <span className="ml-1 font-mono text-xs">{p.collections.length}</span>
              )}
            </summary>
            <ul className="mt-2 space-y-1">
              {collections.map((c) => (
                <li key={c.id}>
                  <label className="inline-flex min-h-6 cursor-pointer items-center gap-2">
                    <input
                      type="checkbox"
                      className="size-4 accent-accent-deep"
                      checked={p.collections.includes(c.id)}
                      onChange={(e) => {
                        const on = e.target.checked;
                        void update((lib, now) => setInCollection(lib, p.key, c.id, on, now));
                      }}
                    />
                    {c.name}
                  </label>
                </li>
              ))}
            </ul>
          </details>
        )}
        <button type="button" onClick={onRemove} className="link min-h-6 cursor-pointer">
          Remove<span className="sr-only"> {title}</span>
        </button>
      </div>
    </li>
  );
}

/** Saved when the reader leaves the field. */
function Note({ paper, update }: { paper: SavedPaper; update: Update }) {
  const [open, setOpen] = useState(paper.note !== "");
  const [text, setText] = useState(paper.note);
  if (!open) {
    return (
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="link mt-2 min-h-6 cursor-pointer text-sm"
      >
        Add a note<span className="sr-only"> to {displayTitle(paper.info.title)}</span>
      </button>
    );
  }
  return (
    <label className="mt-3 block max-w-[68ch]">
      <span className="sr-only">Note on {displayTitle(paper.info.title)}</span>
      <textarea
        // biome-ignore lint/a11y/noAutofocus: opened by the reader to write in
        autoFocus={paper.note === ""}
        value={text}
        rows={Math.min(8, Math.max(2, text.split("\n").length))}
        maxLength={MAX_NOTE}
        placeholder="Your note"
        onChange={(e) => setText(e.target.value)}
        onBlur={() => void update((lib, now) => setNote(lib, paper.key, text, now))}
        className="w-full border-l-2 border-accent/60 bg-card px-3 py-2 text-[0.9375rem] leading-relaxed placeholder:text-ink-faint"
      />
    </label>
  );
}

function ExportButtons({ papers, store }: { papers: readonly SavedPaper[]; store: LibraryStore }) {
  const client = useIndexClient();
  const [state, setState] = useState<"idle" | "busy" | "incomplete">("idle");
  const run = async (format: "bib" | "ris") => {
    setState("busy");
    const missing = papers.filter((p) => p.info.ids === null).map((p) => p.key);
    let failed = 0;
    for (let i = 0; i < missing.length; i += EXPORT_READS) {
      const batch = missing.slice(i, i + EXPORT_READS).map((k) => completePaper(store, client, k));
      failed += (await Promise.allSettled(batch)).filter((r) => r.status === "rejected").length;
    }
    const { library } = store.getSnapshot();
    const list = papers.map((p) => library.papers.get(p.key) ?? p);
    download(`rpde-library.${format}`, format === "bib" ? toBibtex(list) : toRis(list));
    setState(failed > 0 ? "incomplete" : "idle");
  };
  const button = (format: "bib" | "ris", label: string) => (
    <button
      type="button"
      disabled={state === "busy"}
      onClick={() => void run(format)}
      className="min-h-9 cursor-pointer border border-ink px-3 font-medium hover:bg-card disabled:cursor-wait disabled:opacity-60"
    >
      {label}
    </button>
  );
  return (
    <div className="text-sm">
      <div className="flex gap-2">
        {button("bib", "Export BibTeX")}
        {button("ris", "Export RIS")}
      </div>
      <p aria-live="polite" className="mt-1 text-xs text-ink-faint">
        {state === "busy" && "Preparing the file…"}
        {state === "incomplete" && "Some papers are missing details. Try again for the full list."}
      </p>
    </div>
  );
}

function download(name: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

function Suggestions({ all }: { all: readonly SavedPaper[] }) {
  const client = useIndexClient();
  // Fixed while the page is open: saving a suggestion must not reshuffle the list under it.
  const [keys] = useState(() => all.map((p) => p.key));
  const titles = new Map(all.map((p) => [p.key, displayTitle(p.info.title)]));
  const q = useQuery({
    queryKey: ["suggestions", keys],
    queryFn: async () => suggestPapers((await client()).papers, keys),
    staleTime: Number.POSITIVE_INFINITY,
  });
  if (q.isSuccess && q.data.length === 0) return null;
  return (
    <section aria-labelledby="suggestions" className="mt-16">
      <h2 id="suggestions" className="display border-b border-ink pb-2 text-2xl font-medium">
        You may also want
      </h2>
      <p className="mt-2 text-xs text-ink-faint">
        Similar to your {Math.min(SEEDS, keys.length) === 1 ? "saved paper" : "latest saved papers"}
        , worked out in your browser
      </p>
      {q.isPending && <div aria-busy="true" className="shimmer mt-4 h-24" />}
      {q.isError && (
        <p className="mt-4 text-sm text-ink-soft">Suggestions could not be loaded right now.</p>
      )}
      <ol className="mt-2 divide-y divide-rule/70">
        {q.data?.map(({ paper, because }) => (
          <li key={paper.key} className="flex items-start gap-4 py-4">
            <div className="min-w-0 flex-1">
              <Link
                to="/p/$"
                params={{ _splat: paper.key }}
                className="display text-[1.0625rem] leading-snug font-medium underline-offset-4 hover:text-accent-deep hover:underline"
              >
                {displayTitle(paper.title)}
              </Link>
              <p className="mt-1 text-xs text-ink-faint">
                {paper.authors[0] ?? "Unknown"}
                {paper.nAuthors > 1 ? " et al." : ""}
                {paper.venue ? ` · ${displayVenue(paper.venue)}` : ""}
                {paper.year ? ` · ${paper.year}` : ""}
              </p>
              <p className="mt-1 text-xs text-ink-soft">
                Because you saved “{titles.get(because[0] as string) || "a similar paper"}”
                {because.length > 1 &&
                  ` and ${because.length - 1} other${because.length > 2 ? "s" : ""}`}
              </p>
              <p className="mt-1 text-sm">
                <SaveButton paperKey={paper.key} info={() => infoOfSummary(paper)} />
              </p>
            </div>
            <span className="pt-2">
              <span className="sr-only">{paper.cites} citations</span>
              <CitationRule cites={paper.cites} />
            </span>
          </li>
        ))}
      </ol>
    </section>
  );
}
