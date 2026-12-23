import { parsePaperKey } from "@rpde/index-format";
import { useNavigate } from "@tanstack/react-router";
import { type FormEvent, useId, useState } from "react";

const EXAMPLES = ["arxiv:1706.03762", "doi:10.18653/v1/n19-1423", "W2963403868"];

/** Turns what people paste (DOI URLs, arXiv URLs, bare W-ids) into a paper key, or null. */
export function toPaperKey(input: string): string | null {
  const s = input.trim();
  const arxivUrl = /arxiv\.org\/(?:abs|pdf)\/([^\s?#]+?)(?:\.pdf)?(?:[?#].*)?$/i.exec(s);
  if (arxivUrl) return `arxiv:${arxivUrl[1]}`;
  if (/^\d{4}\.\d{4,5}(v\d+)?$/.test(s)) return `arxiv:${s}`;
  if (parsePaperKey(s) === null) return null;
  const doi = /^(?:doi:|https?:\/\/(?:dx\.)?doi\.org\/)?(10\.\d{4,9}\/\S+)$/i.exec(s);
  if (doi) return `doi:${doi[1]}`;
  return s;
}

export function Home() {
  const navigate = useNavigate();
  const [value, setValue] = useState("");
  const [error, setError] = useState<string | null>(null);
  const inputId = useId();
  const errorId = useId();

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const key = toPaperKey(value);
    if (key === null) {
      setError("That doesn't look like a DOI, arXiv id or OpenAlex id.");
      return;
    }
    void navigate({ to: "/p/$", params: { _splat: key } });
  };

  return (
    <section className="grid gap-12 lg:grid-cols-[1fr_18rem]">
      <div>
        <p className="smallcaps rise text-accent" style={{ "--i": 0 } as React.CSSProperties}>
          Catalogue
        </p>
        <h1
          className="display rise mt-4 max-w-3xl text-5xl leading-[1.02] font-medium tracking-tight sm:text-6xl"
          style={{ "--i": 1 } as React.CSSProperties}
        >
          Find a paper. <em className="text-ink-soft">Follow what it cites,</em> and who cites it.
        </h1>
        <form
          onSubmit={submit}
          className="rise mt-12 max-w-2xl"
          style={{ "--i": 2 } as React.CSSProperties}
          noValidate
        >
          <label htmlFor={inputId} className="smallcaps text-ink-soft">
            Look up by DOI, arXiv or OpenAlex id
          </label>
          <div className="mt-2 flex border-b-2 border-ink focus-within:border-accent">
            <input
              id={inputId}
              value={value}
              onChange={(e) => {
                setValue(e.target.value);
                setError(null);
              }}
              aria-invalid={error !== null}
              aria-describedby={error ? errorId : undefined}
              placeholder="10.18653/v1/N19-1423"
              autoComplete="off"
              spellCheck={false}
              className="min-w-0 flex-1 bg-transparent py-3 font-mono text-lg outline-none placeholder:text-ink-faint/70"
            />
            <button
              type="submit"
              className="smallcaps px-4 text-ink transition-colors hover:text-accent"
            >
              Open →
            </button>
          </div>
          <p id={errorId} role="alert" className="mt-2 min-h-5 text-sm text-warn">
            {error}
          </p>
        </form>
      </div>
      <aside
        className="rise border-l border-rule pl-6 text-sm leading-relaxed text-ink-soft"
        style={{ "--i": 3 } as React.CSSProperties}
      >
        <h2 className="smallcaps text-ink">Try</h2>
        <ul className="mt-3 space-y-2 font-mono text-[0.8125rem]">
          {EXAMPLES.map((k) => (
            <li key={k}>
              <button
                type="button"
                className="link inline-flex min-h-6 items-center text-left"
                onClick={() =>
                  void navigate({ to: "/p/$", params: { _splat: toPaperKey(k) ?? k } })
                }
              >
                {k}
              </button>
            </li>
          ))}
        </ul>
        <p className="mt-6">
          Keyword and semantic search are coming next. Every page here is read straight from the
          static index in your browser.
        </p>
      </aside>
    </section>
  );
}
