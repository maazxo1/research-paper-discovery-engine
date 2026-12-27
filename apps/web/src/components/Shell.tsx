import { useQuery } from "@tanstack/react-query";
import { Link, useRouterState } from "@tanstack/react-router";
import type { ReactNode } from "react";
import { useIndexClient } from "../context.js";
import { indexQuery } from "../lib/index-client.js";
import { savedPapers } from "../lib/library/library.js";
import { useLibrary } from "../lib/library/use-library.js";
import { RouteFocus } from "./RouteFocus.js";
import { SearchBox } from "./SearchBox.js";

export function Shell({ children }: { children: ReactNode }) {
  const client = useIndexClient();
  const index = useQuery(indexQuery(client));
  const location = useRouterState({ select: (s) => s.location });
  const saved = useLibrary((s) => savedPapers(s.library).length);
  const onHome = location.pathname === "/";
  const q =
    location.pathname === "/search" ? String((location.search as { q?: unknown }).q ?? "") : "";
  return (
    <>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-10 focus:bg-card focus:px-3 focus:py-2"
      >
        Skip to content
      </a>
      <RouteFocus />
      <header className="mx-auto flex max-w-6xl flex-wrap items-baseline justify-between gap-x-6 gap-y-3 border-b border-ink px-6 pb-3 pt-8">
        <Link to="/" className="group flex items-baseline gap-3">
          <span className="display text-3xl font-semibold tracking-tight">
            RPDE<span className="text-accent">.</span>
          </span>
          <span className="smallcaps hidden text-ink-faint sm:inline">
            Research Paper Discovery Engine
          </span>
        </Link>
        {!onHome && (
          <div className="order-3 w-full md:order-2 md:w-auto md:flex-1 md:max-w-md">
            <SearchBox variant="compact" initial={q} />
          </div>
        )}
        <div className="order-2 flex flex-wrap items-baseline gap-x-5 md:order-3">
          <Link to="/library" className="link inline-flex min-h-6 items-center text-sm font-medium">
            Library
            {saved > 0 && (
              <span className="ml-1.5 font-mono text-xs text-accent-deep">
                {saved}
                <span className="sr-only"> saved papers</span>
              </span>
            )}
          </Link>
          <span className="font-mono text-xs text-ink-faint">
            {index.data
              ? `index v${index.data.v} · ${index.data.manifest.corpus.n_docs.toLocaleString("en")} papers`
              : index.isError
                ? "index unavailable"
                : "opening index…"}
          </span>
        </div>
      </header>
      <main id="main" tabIndex={-1} className="mx-auto max-w-6xl px-6 pb-24 pt-10 outline-none">
        {children}
      </main>
      <footer className="mx-auto max-w-6xl border-t border-rule px-6 py-6 text-xs leading-relaxed text-ink-faint">
        Metadata from{" "}
        <a className="link" href="https://openalex.org">
          OpenAlex
        </a>{" "}
        (CC0),{" "}
        <a className="link" href="https://arxiv.org">
          arXiv
        </a>{" "}
        and the{" "}
        <a className="link" href="https://github.com/princeton-nlp/LitSearch">
          LitSearch
        </a>{" "}
        corpus, derived from{" "}
        <a className="link" href="https://github.com/allenai/s2orc">
          S2ORC
        </a>{" "}
        (ODC-By 1.0).{" "}
        <Link to="/about/data" className="link">
          All data sources and credits
        </Link>
      </footer>
    </>
  );
}
