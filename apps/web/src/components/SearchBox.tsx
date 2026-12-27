import { useNavigate } from "@tanstack/react-router";
import { type FormEvent, startTransition, useEffect, useId, useState } from "react";
import { toPaperKey } from "../lib/paper-key.js";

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
    <search className={hero ? "block max-w-2xl" : "block w-full max-w-md"}>
      <form onSubmit={submit}>
        <label htmlFor={inputId} className={hero ? "smallcaps text-ink-soft" : "sr-only"}>
          Search papers, or paste a DOI, arXiv or OpenAlex id
        </label>
        <div
          className={`flex border-b-2 focus-within:border-accent ${hero ? "mt-2 border-ink" : "border-ink/70"}`}
        >
          <input
            id={inputId}
            type="search"
            name="q"
            value={value}
            onChange={(e) => setValue(e.target.value)}
            aria-describedby={hero ? hintId : undefined}
            placeholder={hero ? "dense retrieval for scientific papers" : "Search papers"}
            autoComplete="off"
            spellCheck={false}
            maxLength={500}
            // biome-ignore lint/a11y/noAutofocus: only on the home page, whose sole job is this box
            autoFocus={autoFocus}
            enterKeyHint="search"
            className={`w-0 min-w-0 flex-1 line-field bg-transparent placeholder:text-ink-faint/70 ${
              hero ? "py-3 text-lg" : "py-1.5 text-sm"
            } [&::-webkit-search-cancel-button]:hidden`}
          />
          <button
            type="submit"
            className={`smallcaps text-ink transition-colors hover:text-accent ${hero ? "px-4" : "min-h-6 px-2"}`}
          >
            {hero ? "Search →" : "Go"}
          </button>
        </div>
        {hero && (
          <p id={hintId} className="mt-2 text-xs leading-relaxed text-ink-faint">
            Try <code className="font-mono">title:</code>,{" "}
            <code className="font-mono">author:</code>,{" "}
            <code className="font-mono">year:2019..2023</code>, "exact phrases" and{" "}
            <code className="font-mono">-exclude</code>.
          </p>
        )}
      </form>
    </search>
  );
}
