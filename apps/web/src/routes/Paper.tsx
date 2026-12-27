import type {
  NeighbourList,
  PaperSummary,
  PaperView,
  SimilarList,
  SimilarReason,
} from "@rpde/index-access";
import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "@tanstack/react-router";
import { type CSSProperties, useEffect } from "react";
import { CitationRule, formatCount } from "../components/CitationRule.js";
import { SaveButton } from "../components/SaveButton.js";
import { useIndexClient } from "../context.js";
import { displayTitle, displayVenue } from "../lib/display-text.js";
import { doiUrl, fullText } from "../lib/full-text.js";
import { paperQuery } from "../lib/index-client.js";
import { infoOfView } from "../lib/library/use-library.js";

const stagger = (i: number) => ({ "--i": i }) as CSSProperties;

export function PaperRoute() {
  const { _splat: key = "" } = useParams({ strict: false }) as { _splat?: string };
  const client = useIndexClient();
  const q = useQuery(paperQuery(client, key));

  useEffect(() => {
    document.title = q.data
      ? `${displayTitle(q.data.title)} · RPDE`
      : "RPDE · Research Paper Discovery Engine";
  }, [q.data]);

  if (q.isPending) return <PaperSkeleton />;
  if (q.isError) return <Failure message={(q.error as Error).message} />;
  if (q.data === null) return <NotFound paperKey={key} />;
  return <PaperPage paper={q.data} />;
}

function authorsLine(names: readonly string[], total: number): string {
  if (names.length === 0) return "Unknown authors";
  const more = total - names.length;
  return more > 0 ? `${names.join(", ")}, and ${more} more` : names.join(", ");
}

export function PaperPage({ paper }: { paper: PaperView }) {
  const read = fullText({ oaUrl: paper.oaUrl, arxiv: paper.ids.arxiv, doi: paper.ids.doi });
  const arxivUrl = paper.ids.arxiv ? `https://arxiv.org/abs/${paper.ids.arxiv}` : null;
  return (
    <article className="grid grid-cols-1 gap-x-12 gap-y-10 lg:grid-cols-[13rem_1fr]">
      <aside
        className="rise order-2 min-w-0 lg:order-1"
        style={stagger(2)}
        aria-label="Identifiers and links"
      >
        <dl className="space-y-5 border-t border-ink pt-4 text-sm">
          <Fact label="Published">{paper.pubDate ?? paper.year ?? "Unknown"}</Fact>
          {paper.venueName && <Fact label="Venue">{displayVenue(paper.venueName)}</Fact>}
          <Fact label="Cited by">
            <span className="font-mono">{paper.cites.toLocaleString("en")}</span>
            <span className="block text-xs text-ink-faint">
              {paper.citations.total.toLocaleString("en")} in this index
            </span>
          </Fact>
          <Fact label="Explore">
            <Link
              to="/graph/$"
              params={{ _splat: paper.key }}
              className="link inline-flex min-h-6 items-center"
            >
              Citation map →
            </Link>
          </Fact>
          <Fact label="Identifiers">
            <ul className="space-y-1 font-mono text-[0.75rem] break-all">
              {paper.ids.openalex && (
                <li>
                  <a
                    className="link inline-flex min-h-6 items-center"
                    href={`https://openalex.org/${paper.ids.openalex}`}
                  >
                    {paper.ids.openalex}
                  </a>
                </li>
              )}
              {paper.ids.doi && (
                <li>
                  <a className="link inline-flex min-h-6 items-center" href={doiUrl(paper.ids.doi)}>
                    doi:{paper.ids.doi}
                  </a>
                </li>
              )}
              {arxivUrl && (
                <li>
                  <a className="link inline-flex min-h-6 items-center" href={arxivUrl}>
                    arXiv:{paper.ids.arxiv}
                  </a>
                </li>
              )}
            </ul>
          </Fact>
        </dl>
      </aside>

      <div className="order-1 min-w-0 lg:order-2">
        <p
          className="smallcaps rise flex flex-wrap items-center gap-x-3 gap-y-1 text-ink-faint"
          style={stagger(0)}
        >
          {paper.venue && <span>{displayVenue(paper.venue)}</span>}
          {paper.year && (
            <span className="font-mono font-medium tracking-normal">{paper.year}</span>
          )}
          {paper.openAccess && <span className="text-accent">Open access</span>}
          {paper.preprint && <span>Preprint</span>}
        </p>
        <h1
          className="display rise mt-3 text-4xl leading-[1.08] font-medium tracking-tight text-balance sm:text-5xl"
          style={stagger(1)}
        >
          {displayTitle(paper.title)}
        </h1>
        <p className="rise mt-5 text-base leading-relaxed text-ink-soft" style={stagger(2)}>
          {authorsLine(paper.authorList, paper.nAuthors)}
        </p>
        <p className="rise mt-6 flex flex-wrap items-center gap-x-4 gap-y-2" style={stagger(2)}>
          {read && (
            <a
              href={read.url}
              className="inline-flex min-h-11 items-center bg-accent-deep px-5 font-medium text-card transition-colors hover:bg-ink"
            >
              Read full paper
              <span className="ml-2" aria-hidden="true">
                ↗
              </span>
            </a>
          )}
          <SaveButton paperKey={paper.key} info={() => infoOfView(paper)} variant="page" />
          {read && (
            <span className="text-sm text-ink-faint">
              {read.free ? "Free copy" : "Publisher's page, may need a subscription"}
            </span>
          )}
        </p>

        {paper.retracted && (
          <p
            role="note"
            className="mt-6 border-l-4 border-warn bg-card px-4 py-3 text-sm text-warn"
          >
            <strong className="smallcaps mr-2">Retracted</strong>
            This paper has been retracted. Check the publisher's notice before relying on it.
          </p>
        )}

        <section aria-labelledby="abstract" className="rise mt-10 max-w-[68ch]" style={stagger(3)}>
          <h2 id="abstract" className="smallcaps text-ink">
            Abstract
          </h2>
          {paper.abstract ? (
            <p className="dropcap display mt-3 text-[1.1875rem] leading-[1.65] font-[350]">
              {paper.abstract}
            </p>
          ) : (
            <p className="mt-3 text-ink-faint italic">No abstract is available for this paper.</p>
          )}
        </section>

        <SimilarPapers list={paper.similar} />

        <div className="mt-16 grid grid-cols-1 gap-12 xl:grid-cols-2">
          <Neighbours
            id="references"
            title="References"
            caption="Papers it cites, in this index"
            list={paper.references}
            external={paper.nRefsExternal}
          />
          <Neighbours
            id="citations"
            title="Cited by"
            caption="Most influential citing papers first"
            list={paper.citations}
          />
        </div>
      </div>
    </article>
  );
}

const REASON_LABEL: Record<SimilarReason, string> = {
  "cited-together": "Cited together",
  "shared-references": "Shares references",
  "similar-text": "Similar text",
};

function SimilarPapers({ list }: { list: SimilarList }) {
  if (list.items.length === 0) return null;
  return (
    <section aria-labelledby="similar" className="mt-16 min-w-0">
      <div className="flex items-baseline justify-between border-b border-ink pb-2">
        <h2 id="similar" className="display text-2xl font-medium">
          Similar papers
        </h2>
        <span className="font-mono text-xs text-ink-faint">{list.total.toLocaleString("en")}</span>
      </div>
      <p className="mt-2 text-xs text-ink-faint">
        From shared citations and similar text, learned from held-out citations
      </p>
      <ol className="mt-3 grid grid-cols-1 gap-x-12 divide-y divide-rule/70 xl:grid-cols-2 xl:divide-y-0">
        {list.items.map((p) => (
          <NeighbourItem key={p.key} paper={p} reasons={p.reasons} />
        ))}
      </ol>
      {list.partial && (
        <p className="mt-3 text-xs text-ink-faint">Some similar papers could not be loaded.</p>
      )}
    </section>
  );
}

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <dt className="smallcaps text-ink-faint">{label}</dt>
      <dd className="mt-1 leading-snug">{children}</dd>
    </div>
  );
}

function Neighbours({
  id,
  title,
  caption,
  list,
  external,
}: {
  id: string;
  title: string;
  caption: string;
  list: NeighbourList;
  external?: number;
}) {
  return (
    <section aria-labelledby={id} className="min-w-0">
      <div className="flex items-baseline justify-between border-b border-ink pb-2">
        <h2 id={id} className="display text-2xl font-medium">
          {title}
        </h2>
        <span className="font-mono text-xs text-ink-faint">{list.total.toLocaleString("en")}</span>
      </div>
      <p className="mt-2 text-xs text-ink-faint">{caption}</p>
      {list.items.length === 0 ? (
        <p className="mt-6 text-sm text-ink-faint italic">
          None in this index
          {external !== undefined && external > 0 ? ` (${formatCount(external)} outside it).` : "."}
        </p>
      ) : (
        <ol className="mt-3 divide-y divide-rule/70">
          {list.items.map((p) => (
            <NeighbourItem key={p.key} paper={p} />
          ))}
        </ol>
      )}
      {(list.partial || list.total > list.items.length) && (
        <p className="mt-3 text-xs text-ink-faint">
          Showing {list.items.length} of {list.total.toLocaleString("en")}.
        </p>
      )}
    </section>
  );
}

function NeighbourItem({
  paper,
  reasons,
}: {
  paper: PaperSummary;
  reasons?: readonly SimilarReason[];
}) {
  return (
    <li className="group flex items-start gap-4 py-3">
      <div className="w-0 min-w-0 flex-1 wrap-anywhere">
        <Link
          to="/p/$"
          params={{ _splat: paper.key }}
          className="display wrap-anywhere text-[1.0625rem] leading-snug font-medium decoration-rule underline-offset-4 group-hover:text-accent-deep group-hover:underline"
        >
          {displayTitle(paper.title)}
        </Link>
        <p className="mt-1 truncate text-xs text-ink-faint">
          {paper.authors[0] ?? "Unknown"}
          {paper.nAuthors > 1 ? " et al." : ""}
          {paper.venue ? ` · ${displayVenue(paper.venue)}` : ""}
          {paper.year ? ` · ${paper.year}` : ""}
          {paper.retracted && <span className="ml-2 font-semibold text-warn">Retracted</span>}
        </p>
        {reasons !== undefined && reasons.length > 0 && (
          <p className="mt-1 text-xs text-ink-faint">
            <span className="sr-only">Why similar: </span>
            {reasons.map((r) => REASON_LABEL[r]).join(" · ")}
          </p>
        )}
      </div>
      <span className="pt-2">
        <span className="sr-only">{paper.cites} citations</span>
        <CitationRule cites={paper.cites} />
      </span>
    </li>
  );
}

function PaperSkeleton() {
  return (
    <div aria-busy="true" className="grid gap-12 lg:grid-cols-[13rem_1fr]">
      <output className="sr-only">Loading paper…</output>
      <div className="order-2 space-y-4 lg:order-1">
        {[0, 1, 2].map((i) => (
          <div key={i} className="shimmer h-10" />
        ))}
      </div>
      <div className="order-1 space-y-4 lg:order-2">
        <div className="shimmer h-3 w-40" />
        <div className="shimmer h-12 w-11/12" />
        <div className="shimmer h-12 w-2/3" />
        <div className="shimmer mt-8 h-4 w-1/2" />
        <div className="mt-10 space-y-3">
          {[0, 1, 2, 3, 4].map((i) => (
            <div key={i} className="shimmer h-4" />
          ))}
        </div>
      </div>
    </div>
  );
}

export function NotFound({ paperKey }: { paperKey: string }) {
  return (
    <section className="max-w-2xl">
      <p className="smallcaps text-accent">Not in the catalogue</p>
      <h1 className="display mt-3 text-4xl font-medium">We couldn't find that paper.</h1>
      <p className="mt-4 leading-relaxed text-ink-soft">
        No paper in this index has the key <code className="font-mono text-ink">{paperKey}</code>.
        It may be outside the current corpus, or the identifier may be mistyped.
      </p>
      <p className="mt-6">
        <Link to="/" className="link">
          ← Look up another paper
        </Link>
      </p>
    </section>
  );
}

export function Failure({ message }: { message: string }) {
  return (
    <section role="alert" className="max-w-2xl">
      <p className="smallcaps text-warn">Something went wrong</p>
      <h1 className="display mt-3 text-4xl font-medium">The index could not be read.</h1>
      <p className="mt-4 text-ink-soft">
        Try again in a moment. If it keeps happening, the index may be updating.
      </p>
      <p className="mt-4 font-mono text-xs text-ink-faint">{message}</p>
    </section>
  );
}
