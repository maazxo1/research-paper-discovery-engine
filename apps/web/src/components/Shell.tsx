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
  const corpus = index.data?.manifest;
  return (
    <div className="flex min-h-dvh flex-col">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-10 focus:bg-card focus:px-3 focus:py-2"
      >
        Skip to content
      </a>
      <RouteFocus />
      <header className="border-b border-ink">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-8 gap-y-3 px-6 py-4">
          <Link to="/" className="flex items-baseline gap-3">
            <span className="display text-3xl leading-none font-semibold tracking-tight">
              RPDE<span className="text-accent">.</span>
            </span>
            {onHome && (
              <span className="hidden text-sm text-ink-soft sm:inline">
                Research Paper Discovery Engine
              </span>
            )}
          </Link>
          {!onHome && (
            <div className="order-3 w-full md:order-2 md:w-auto md:max-w-xl md:flex-1">
              <SearchBox variant="compact" initial={q} />
            </div>
          )}
          <nav aria-label="Main" className="order-2 md:order-3">
            <ul className="flex items-center gap-x-5 text-sm sm:gap-x-6">
              <li>
                <NavLink to="/library">
                  Library
                  {saved > 0 && (
                    <span className="ml-1.5 font-mono text-xs text-accent-deep">
                      {saved}
                      <span className="sr-only"> saved papers</span>
                    </span>
                  )}
                </NavLink>
              </li>
              <li>
                <NavLink to="/help">Search tips</NavLink>
              </li>
              <li className="hidden sm:block">
                <NavLink to="/about/data">Data sources</NavLink>
              </li>
            </ul>
          </nav>
        </div>
      </header>
      <main
        id="main"
        tabIndex={-1}
        className="mx-auto w-full max-w-6xl flex-1 px-6 pb-24 pt-10 outline-none"
      >
        {children}
      </main>
      <footer className="border-t border-ink bg-paper-deep/60 text-sm">
        <div className="mx-auto grid max-w-6xl grid-cols-2 gap-x-8 gap-y-9 px-6 pt-10 pb-8 md:grid-cols-[1.8fr_1fr_1fr]">
          <div className="col-span-2 max-w-[46ch] md:col-span-1">
            <p className="display text-xl font-semibold">
              RPDE<span className="text-accent">.</span>
            </p>
            <p className="mt-2 leading-relaxed text-ink-soft">
              A free search engine for research papers, built as a database course project.
            </p>
            <p className="mt-2 text-xs leading-relaxed text-ink-faint">
              {corpus
                ? `${corpus.corpus.n_docs.toLocaleString("en")} papers. Index ${index.data?.v}, built ${longDate(corpus.built_at)}.`
                : index.isError
                  ? "The index could not be opened. Reload the page to try again."
                  : "Opening the index…"}
            </p>
          </div>
          <FooterGroup title="Use it">
            <FooterItem>
              <Link to="/" className="footer-link">
                New search
              </Link>
            </FooterItem>
            <FooterItem>
              <Link to="/library" className="footer-link">
                Saved papers
              </Link>
            </FooterItem>
            <FooterItem>
              <Link to="/help" className="footer-link">
                How to search
              </Link>
            </FooterItem>
          </FooterGroup>
          <FooterGroup title="The project">
            <FooterItem>
              <Link to="/about/data" className="footer-link">
                All data sources and credits
              </Link>
            </FooterItem>
            <FooterItem>
              <a href={REPO} className="footer-link">
                Source code
              </a>
            </FooterItem>
            <FooterItem>
              <a href={`${REPO}/issues`} className="footer-link">
                Report a problem
              </a>
            </FooterItem>
          </FooterGroup>
        </div>
        <p className="mx-auto max-w-6xl px-6 pb-8 text-xs leading-relaxed text-ink-faint">
          Paper details from{" "}
          <a className="link" href="https://openalex.org">
            OpenAlex
          </a>{" "}
          (CC0),{" "}
          <a className="link" href="https://arxiv.org">
            arXiv
          </a>{" "}
          and{" "}
          <a className="link" href="https://github.com/allenai/s2orc">
            S2ORC
          </a>{" "}
          (ODC-By 1.0).
        </p>
      </footer>
    </div>
  );
}

const REPO = "https://github.com/maazxo1/research-paper-discovery-engine";

const longDate = (iso: string): string =>
  new Date(iso).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });

function NavLink({
  to,
  children,
}: {
  to: "/library" | "/help" | "/about/data";
  children: ReactNode;
}) {
  return (
    <Link
      to={to}
      activeProps={{ className: "border-accent" }}
      inactiveProps={{ className: "border-transparent hover:border-rule" }}
      className="inline-flex min-h-8 items-center border-b-2 pt-0.5 font-medium transition-colors hover:text-accent-deep"
    >
      {children}
    </Link>
  );
}

function FooterGroup({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div>
      <h2 className="font-semibold">{title}</h2>
      <ul className="mt-2">{children}</ul>
    </div>
  );
}

const FooterItem = ({ children }: { children: ReactNode }) => <li>{children}</li>;
