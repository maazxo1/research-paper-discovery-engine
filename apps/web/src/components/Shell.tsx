import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import type { ReactNode } from "react";
import { useIndexClient } from "../context.js";
import { indexQuery } from "../lib/index-client.js";

export function Shell({ children }: { children: ReactNode }) {
  const client = useIndexClient();
  const index = useQuery(indexQuery(client));
  return (
    <>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-10 focus:bg-card focus:px-3 focus:py-2"
      >
        Skip to content
      </a>
      <header className="mx-auto flex max-w-6xl items-baseline justify-between gap-6 border-b border-ink px-6 pb-3 pt-8">
        <Link to="/" className="group flex items-baseline gap-3">
          <span className="display text-3xl font-semibold tracking-tight">
            RPDE<span className="text-accent">.</span>
          </span>
          <span className="smallcaps hidden text-ink-faint sm:inline">
            Research Paper Discovery Engine
          </span>
        </Link>
        <span className="font-mono text-xs text-ink-faint">
          {index.data
            ? `index v${index.data.v} · ${index.data.manifest.corpus.n_docs.toLocaleString("en")} papers`
            : index.isError
              ? "index unavailable"
              : "opening index…"}
        </span>
      </header>
      <main id="main" className="mx-auto max-w-6xl px-6 pb-24 pt-10">
        {children}
      </main>
      <footer className="mx-auto max-w-6xl border-t border-rule px-6 py-6 text-xs leading-relaxed text-ink-faint">
        Metadata from{" "}
        <a className="link" href="https://openalex.org">
          OpenAlex
        </a>{" "}
        (CC0) and the{" "}
        <a className="link" href="https://github.com/princeton-nlp/LitSearch">
          LitSearch
        </a>{" "}
        corpus, derived from{" "}
        <a className="link" href="https://github.com/allenai/s2orc">
          S2ORC
        </a>{" "}
        (ODC-By 1.0).
      </footer>
    </>
  );
}
