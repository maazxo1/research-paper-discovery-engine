/**
 * A typographic rule whose length is the paper's citation count on a log scale
 * (1 → a tick, 100k+ → full width), so a list can be scanned for influence at a glance.
 */
const FULL = Math.log10(100_000 + 1);

export function citationFraction(cites: number): number {
  return Math.min(1, Math.log10(Math.max(0, cites) + 1) / FULL);
}

export function CitationRule({ cites, label = false }: { cites: number; label?: boolean }) {
  const pct = Math.max(2, Math.round(citationFraction(cites) * 100));
  return (
    <span
      className={`flex shrink-0 items-center gap-2 ${label ? "w-36" : "w-28"}`}
      aria-hidden="true"
    >
      <span className="relative h-px flex-1 bg-rule">
        <span className="absolute inset-y-[-1px] left-0 bg-accent" style={{ width: `${pct}%` }} />
      </span>
      <span
        className={`text-right font-mono text-[0.6875rem] text-ink-faint tabular-nums ${label ? "" : "w-10"}`}
      >
        {formatCount(cites)}
        {label && <span className="ml-1 font-sans">{cites === 1 ? "citation" : "citations"}</span>}
      </span>
    </span>
  );
}

export function formatCount(n: number): string {
  if (n < 1000) return String(n);
  if (n < 10_000) return `${(n / 1000).toFixed(1).replace(/\.0$/, "")}k`;
  if (n < 1_000_000) return `${Math.round(n / 1000)}k`;
  return `${(n / 1_000_000).toFixed(1).replace(/\.0$/, "")}M`;
}
