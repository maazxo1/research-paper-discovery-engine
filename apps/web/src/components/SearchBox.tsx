import { Link, useNavigate } from "@tanstack/react-router";
import { type FormEvent, startTransition, useEffect, useId, useState } from "react";
import { toPaperKey } from "../lib/paper-key.js";
import { SearchIcon } from "./icons.js";

/**
 * One box for both jobs: an identifier (DOI, arXiv, OpenAlex id, or their URLs) opens that
 * paper directly; anything else is a search. Fielded syntax (`title:`, `author:`, `year:`,
 * quotes, `-term`) is passed through to the query parser.
 */
export function SearchBox({
  initial = "",
  variant,
  autoFocus = false,
}: {
  initial?: string;
  variant: "hero" | "compact";
  autoFocus?: boolean;
}) {
  const navigate = useNavigate();
  const [value, setValue] = useState(initial);
  const inputId = useId();
  const hintId = useId();
  // The header box follows the URL (back/forward, clicking a suggestion).
  useEffect(() => setValue(initial), [initial]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const q = value.trim();
    if (q === "") return;
    const key = toPaperKey(q);
    // A transition: React renders the next page interruptibly instead of inside this event
    // (updates from discrete events like submit are otherwise rendered synchronously).
    startTransition(() => {
      if (key !== null) void navigate({ to: "/p/$", params: { _splat: key } });
      else void navigate({ to: "/search", search: { q } });
    });
  };

  const hero = variant === "hero";
  return (
    <search className={hero ? "block max-w-2xl" : "block w-full"}>
      <form onSubmit={submit}>
        <label htmlFor={inputId} className="sr-only">
          Search papers, or paste a DOI, arXiv or OpenAlex id
        </label>
        <div className={`flex border border-ink bg-card ${hero ? "min-h-14" : "min-h-10"}`}>
          <input
            id={inputId}
            type="search"
            name="q"
            value={value}
            onChange={(e) => setValue(e.target.value)}
            aria-describedby={hero ? hintId : undefined}
            placeholder={hero ? "Title, topic or author" : "Search papers"}
            autoComplete="off"
            spellCheck={false}
            maxLength={500}
            // biome-ignore lint/a11y/noAutofocus: only on the home page, whose sole job is this box
            autoFocus={autoFocus}
            enterKeyHint="search"
            className={`box-field w-0 min-w-0 flex-1 bg-transparent placeholder:text-ink-faint ${
              hero ? "px-4 text-lg" : "px-3 text-[0.9375rem]"
            } [&::-webkit-search-cancel-button]:hidden`}
          />
          <button
            type="submit"
            aria-label="Search"
            className={`inline-flex cursor-pointer items-center justify-center gap-2 bg-accent-deep font-medium text-card transition-colors hover:bg-ink ${
              hero ? "px-4 sm:px-6" : "px-3"
            }`}
          >
            <SearchIcon size={hero ? 20 : 17} />
            {hero && <span className="hidden sm:inline">Search</span>}
          </button>
        </div>
        {hero && (
          <p id={hintId} className="mt-2.5 text-sm leading-relaxed text-ink-faint">
            You can also paste a DOI or an arXiv link.{" "}
            <Link to="/help" className="link">
              More search tips
            </Link>
          </p>
        )}
      </form>
    </search>
  );
}
