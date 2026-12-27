import { useQuery } from "@tanstack/react-query";
import { type ReactNode, useEffect } from "react";
import { useIndexClient } from "../context.js";
import { indexQuery } from "../lib/index-client.js";

interface Source {
  readonly name: string;
  readonly href: string;
  readonly terms: string;
  readonly use: string;
  readonly cite?: { readonly text: string; readonly href: string };
}

const DATA: readonly Source[] = [
  {
    name: "OpenAlex",
    href: "https://openalex.org",
    terms: "CC0",
    use: "Titles, abstracts, authors, venues, citations and links to free copies for most papers here.",
    cite: {
      text: "Priem, Piwowar & Orr (2022). OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts.",
      href: "https://arxiv.org/abs/2205.01833",
    },
  },
  {
    name: "arXiv",
    href: "https://arxiv.org",
    terms: "Metadata CC0",
    use: "New computer science papers, collected daily. Thank you to arXiv for use of its open access interoperability.",
  },
  {
    name: "Retraction Watch",
    href: "https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/",
    terms: "Open data, published by Crossref",
    use: "Which papers have been retracted. They are left out of results and marked on their own pages.",
  },
  {
    name: "LitSearch",
    href: "https://github.com/princeton-nlp/LitSearch",
    terms: "Corpus from S2ORC, ODC-By 1.0",
    use: "Part of the collection, and the test questions that search quality is measured on.",
    cite: {
      text: "Ajith et al. (2024). LitSearch: A Retrieval Benchmark for Scientific Literature Search.",
      href: "https://arxiv.org/abs/2407.18940",
    },
  },
  {
    name: "S2ORC",
    href: "https://github.com/allenai/s2orc",
    terms: "ODC-By 1.0",
    use: "The Semantic Scholar corpus that LitSearch's papers come from.",
    cite: {
      text: "Lo et al. (2020). S2ORC: The Semantic Scholar Open Research Corpus.",
      href: "https://aclanthology.org/2020.acl-main.447/",
    },
  },
];

const MODELS: readonly Source[] = [
  {
    name: "Qwen3-Embedding-0.6B",
    href: "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B",
    terms: "Apache 2.0",
    use: "Compares a search with papers by meaning.",
  },
  {
    name: "bge-reranker-base",
    href: "https://huggingface.co/BAAI/bge-reranker-base",
    terms: "MIT",
    use: "Reads the first results next to the search and refines their order.",
  },
];

/** `/about/data`: where the papers come from, on what terms, and how to cite the sources. */
export function DataSources() {
  const index = useQuery(indexQuery(useIndexClient()));
  useEffect(() => {
    document.title = "Data sources · RPDE";
  }, []);
  return (
    <article className="max-w-3xl">
      <h1 className="display text-4xl leading-tight font-medium text-balance">Data sources</h1>
      <p className="mt-4 leading-relaxed text-ink-soft">
        RPDE searches titles, abstracts and citations. It does not hold the papers themselves; it
        links to the publisher or to a free copy where there is one.
        {index.data !== undefined &&
          ` The index holds ${index.data.manifest.corpus.n_docs.toLocaleString("en")} papers and was built on ${index.data.manifest.built_at.slice(0, 10)}.`}
      </p>
      <Group title="Papers">{DATA.map(Entry)}</Group>
      <Group title="Models">{MODELS.map(Entry)}</Group>
    </article>
  );
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mt-12">
      <h2 className="display text-2xl font-medium">{title}</h2>
      <ul className="mt-4 border-t border-ink">{children}</ul>
    </section>
  );
}

function Entry(s: Source) {
  return (
    <li
      key={s.name}
      className="grid gap-x-8 gap-y-2 border-b border-rule py-5 sm:grid-cols-[13rem_1fr]"
    >
      <div>
        <h3 className="font-medium">
          <a className="link" href={s.href}>
            {s.name}
          </a>
        </h3>
        <p className="mt-1 text-xs text-ink-faint">{s.terms}</p>
      </div>
      <div className="text-sm leading-relaxed text-ink-soft">
        <p>{s.use}</p>
        {s.cite && (
          <p className="mt-2 text-xs">
            Cite:{" "}
            <a className="link" href={s.cite.href}>
              {s.cite.text}
            </a>
          </p>
        )}
      </div>
    </li>
  );
}
