import { Link } from "@tanstack/react-router";
import type { CSSProperties } from "react";
import { SearchBox } from "../components/SearchBox.js";

export { toPaperKey } from "../lib/paper-key.js";

const stagger = (i: number) => ({ "--i": i }) as CSSProperties;

const SEARCHES = [
  "contrastive learning for sentence embeddings",
  'title:"graph neural networks" year:2019..2022',
  "author:hinton distillation",
  "retrieval augmented generation -survey",
];
const PAPERS = ["arxiv:1706.03762", "doi:10.18653/v1/n19-1423", "W2963403868"];

export function Home() {
  return (
    <section className="grid gap-12 lg:grid-cols-[1fr_18rem]">
      <div>
        <p className="smallcaps rise text-accent" style={stagger(0)}>
          Catalogue
        </p>
        <h1
          className="display rise mt-4 max-w-3xl text-5xl leading-[1.02] font-medium tracking-tight sm:text-6xl"
          style={stagger(1)}
        >
          Find a paper. <em className="text-ink-soft">Follow what it cites,</em> and who cites it.
        </h1>
        <div className="rise mt-12" style={stagger(2)}>
          <SearchBox variant="hero" autoFocus />
        </div>
      </div>
      <aside
        className="rise border-l border-rule pl-6 text-sm leading-relaxed text-ink-soft"
        style={stagger(3)}
      >
        <h2 className="smallcaps text-ink">Try a search</h2>
        <ul className="mt-3 space-y-2">
          {SEARCHES.map((q) => (
            <li key={q}>
              <Link to="/search" search={{ q }} className="link inline-flex min-h-6 items-center">
                {q}
              </Link>
            </li>
          ))}
        </ul>
        <h2 className="smallcaps mt-8 text-ink">Or open a paper</h2>
        <ul className="mt-3 space-y-2 font-mono text-[0.8125rem]">
          {PAPERS.map((k) => (
            <li key={k}>
              <Link
                to="/p/$"
                params={{ _splat: k }}
                className="link inline-flex min-h-6 items-center"
              >
                {k}
              </Link>
            </li>
          ))}
        </ul>
        <p className="mt-8">
          Results combine keyword and meaning-based matching. Paper details are read straight from
          the static index in your browser.
        </p>
      </aside>
    </section>
  );
}
