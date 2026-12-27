import { Link } from "@tanstack/react-router";
import { useEffect } from "react";

/** Field words raise the papers that match; only `-`, `year:` and `type:` leave papers out. */
const OPERATORS: readonly { readonly form: string; readonly does: string; readonly q: string }[] = [
  {
    form: "title:",
    does: "Prefers papers with the word in the title.",
    q: "title:attention translation",
  },
  { form: "author:", does: "Prefers papers by this surname.", q: "author:hinton distillation" },
  { form: "venue:", does: "Prefers a journal or conference.", q: "venue:nature protein structure" },
  {
    form: "-word",
    does: "Leaves out papers that use the word.",
    q: "retrieval augmented generation -survey",
  },
  {
    form: '-"…"',
    does: "Leaves out papers that use the phrase.",
    q: 'image classification -"deep learning"',
  },
  {
    form: "year:",
    does: "Only this year or range. Also >2020.",
    q: "transformers year:2019..2021",
  },
  {
    form: "type:",
    does: "Only article, preprint or proceedings.",
    q: "type:preprint language models",
  },
];

const IDS = ["arxiv:1706.03762", "doi:10.18653/v1/n19-1423", "W2194775991"];

/** `/help`: how to search, and what the search does and does not cover. */
export function HelpRoute() {
  useEffect(() => {
    document.title = "Search tips · RPDE";
  }, []);
  return (
    <article className="max-w-3xl">
      <h1 className="display text-4xl leading-tight font-medium">Search tips</h1>
      <p className="mt-4 max-w-[62ch] leading-relaxed text-ink-soft">
        Plain words are usually enough. Papers are found by the words they use and also by their
        meaning, so you can describe a paper without knowing its title or the technical term.
      </p>

      <h2 className="display mt-12 text-2xl font-medium">Be more exact</h2>
      <ul className="mt-4 border-t border-ink">
        {OPERATORS.map((o) => (
          <li
            key={o.form}
            className="grid items-baseline gap-x-6 gap-y-1 border-b border-rule py-3 sm:grid-cols-[5.5rem_1fr_1fr]"
          >
            <code className="font-mono text-sm font-medium">{o.form}</code>
            <span className="text-sm text-ink-soft">{o.does}</span>
            <Link
              to="/search"
              search={{ q: o.q }}
              className="link inline-flex min-h-6 items-center text-sm wrap-anywhere"
            >
              {o.q}
            </Link>
          </li>
        ))}
      </ul>

      <h2 className="display mt-12 text-2xl font-medium">Go straight to a paper</h2>
      <p className="mt-3 max-w-[62ch] text-sm leading-relaxed text-ink-soft">
        Paste a DOI, an arXiv number, an OpenAlex id or a link to any of them into the search box.
        These all work:
      </p>
      <ul className="mt-3 flex flex-wrap gap-x-6 gap-y-1 font-mono text-sm">
        {IDS.map((k) => (
          <li key={k}>
            <Link
              to="/p/$"
              params={{ _splat: k }}
              className="link inline-flex min-h-6 items-center wrap-anywhere"
            >
              {k}
            </Link>
          </li>
        ))}
      </ul>

      <h2 className="display mt-12 text-2xl font-medium">What to expect</h2>
      <ul className="mt-3 max-w-[62ch] list-disc space-y-2 pl-5 text-sm leading-relaxed text-ink-soft">
        <li>Titles and abstracts are searched, not the full text of the papers.</li>
        <li>Most papers are about computer science. Other fields are covered thinly.</li>
        <li>Retracted papers are left out of the results. Their own pages say so.</li>
        <li>
          Saved papers stay in this browser. Clearing its data removes them, so export the ones you
          need.
        </li>
        <li>
          For a full literature review, search a larger index as well. This one does not hold every
          paper.
        </li>
      </ul>
    </article>
  );
}
