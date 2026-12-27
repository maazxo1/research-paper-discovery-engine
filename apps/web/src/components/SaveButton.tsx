/** Saves a paper to the library, or removes it. */
import { useState } from "react";
import { useIndexClient } from "../context.js";
import { displayTitle } from "../lib/display-text.js";
import { isSaved, LibraryError, type PaperInfo, removePaper } from "../lib/library/library.js";
import { save, useLibrary, useLibraryStore } from "../lib/library/use-library.js";

export function SaveButton({
  paperKey,
  info,
  variant = "row",
}: {
  readonly paperKey: string;
  readonly info: () => PaperInfo;
  readonly variant?: "row" | "page";
}) {
  const store = useLibraryStore();
  const client = useIndexClient();
  const saved = useLibrary((s) => isSaved(s.library, paperKey));
  // A note is the reader's own work: such a paper is only removed on the library page, with undo.
  const hasNote = useLibrary((s) => (s.library.papers.get(paperKey)?.note ?? "") !== "");
  const [problem, setProblem] = useState<string | null>(null);
  const toggle = async () => {
    setProblem(null);
    try {
      if (!saved) await save(store, client, paperKey, info());
      else if (hasNote) setProblem("It has a note. Remove it in your library.");
      else await store.update((lib, now) => removePaper(lib, paperKey, now));
    } catch (e) {
      if (!(e instanceof LibraryError)) throw e;
      setProblem(e.message);
    }
  };
  return (
    <span className="inline-flex flex-wrap items-center gap-x-3">
      <button
        type="button"
        aria-pressed={saved}
        aria-label={`Save to library: ${displayTitle(info().title)}`}
        onClick={() => void toggle()}
        className={
          variant === "page"
            ? `inline-flex min-h-11 cursor-pointer items-center gap-2 border border-ink px-5 font-medium transition-colors ${saved ? "bg-ink text-card" : "hover:bg-card"}`
            : `inline-flex min-h-6 cursor-pointer items-center gap-1.5 ${saved ? "font-medium text-accent-deep" : "link"}`
        }
      >
        <Bookmark filled={saved} />
        {saved ? "Saved" : "Save"}
      </button>
      {problem && (
        <span role="status" className="text-sm text-warn">
          {problem}
        </span>
      )}
    </span>
  );
}

function Bookmark({ filled }: { filled: boolean }) {
  return (
    <svg width="11" height="14" viewBox="0 0 11 14" aria-hidden="true">
      <path
        d="M1 1h9v11.5L5.5 9 1 12.5z"
        fill={filled ? "currentColor" : "none"}
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinejoin="round"
      />
    </svg>
  );
}
