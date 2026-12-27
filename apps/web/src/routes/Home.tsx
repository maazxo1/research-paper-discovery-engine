import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import type { CSSProperties } from "react";
import { Lineage } from "../components/Lineage.js";
import { SearchBox } from "../components/SearchBox.js";
import { useIndexClient } from "../context.js";
import { indexQuery } from "../lib/index-client.js";

export { toPaperKey } from "../lib/paper-key.js";

const stagger = (i: number) => ({ "--i": i }) as CSSProperties;

/** One search of each kind: a topic, a description, and an author with a topic. */
const EXAMPLES = [
  "contrastive learning for sentence embeddings",
  "neural networks forget old tasks when trained on new ones",
  "author:hinton distillation",
];

const SUBJECTS: readonly { readonly name: string; readonly topics: readonly string[] }[] = [
  {
    name: "Language",
    topics: [
      "Large language models",
      "Machine translation",
      "Question answering",
      "Sentiment analysis",
    ],
  },
  {
    name: "Vision",
    topics: ["Object detection", "Image segmentation", "Image generation", "Face recognition"],
  },
  {
    name: "Learning",
    topics: [
      "Reinforcement learning",
      "Graph neural networks",
      "Federated learning",
      "Transfer learning",
    ],
  },
  {
    name: "Data",
    topics: ["Query optimization", "Information retrieval", "Recommender systems", "Data mining"],
  },
  {
    name: "Systems and security",
    topics: ["Intrusion detection", "Edge computing", "Distributed consensus", "Blockchain"],
  },
  {
    name: "People",
    topics: [
      "Human-computer interaction",
      "Accessibility",
      "Social network analysis",
      "E-learning",
    ],
  },
];

export function Home() {
  const index = useQuery(indexQuery(useIndexClient()));
  const papers = index.data?.manifest.corpus.n_docs.toLocaleString("en");
  return (
    <>
      <div className="grid grid-cols-1 gap-x-16 gap-y-14 lg:grid-cols-[minmax(0,1fr)_25rem]">
        <section>
          <h1
            className="display rise max-w-2xl text-5xl leading-[1.04] font-medium tracking-tight text-balance sm:text-6xl"
            style={stagger(0)}
          >
            Find a paper. Follow what it cites, and who cites it.
          </h1>
          <p
            className="rise mt-6 max-w-[54ch] text-lg leading-relaxed text-ink-soft"
            style={stagger(1)}
          >
            Search {papers ?? "a million"} research papers, mostly computer science. Use a title, an
            author, or describe what you remember.
          </p>
          <div className="rise mt-8" style={stagger(2)}>
            <SearchBox variant="hero" autoFocus />
            <div className="mt-6 text-sm">
              <h2 className="smallcaps text-ink-faint">Try one of these</h2>
              <ul className="mt-2 space-y-1">
                {EXAMPLES.map((q) => (
                  <li key={q}>
                    <Link
                      to="/search"
                      search={{ q }}
                      className="link inline-flex min-h-7 items-center text-ink-soft"
                    >
                      {q}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>
        <div className="rise" style={stagger(3)}>
          <Lineage />
        </div>
      </div>

      <section aria-labelledby="subjects" className="mt-20 border-t border-ink pt-8">
        <h2 id="subjects" className="display text-3xl font-medium">
          Browse by subject
        </h2>
        <div className="mt-7 grid grid-cols-2 gap-x-8 gap-y-9 md:grid-cols-3">
          {SUBJECTS.map((s) => (
            <div key={s.name}>
              <h3 className="display text-xl font-medium">{s.name}</h3>
              <ul className="mt-2">
                {s.topics.map((t) => (
                  <li key={t}>
                    <Link
                      to="/search"
                      search={{ q: t.toLowerCase() }}
                      className="inline-flex min-h-8 items-center text-[0.9375rem] text-ink-soft decoration-accent underline-offset-4 hover:text-accent-deep hover:underline"
                    >
                      {t}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>
    </>
  );
}
