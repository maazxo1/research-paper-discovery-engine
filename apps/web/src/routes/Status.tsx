import { useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, type ReactNode, useEffect, useState } from "react";
import { fetchStatus, harvestState, type SiteStatus, StatusTokenError } from "../lib/status-api.js";

/** Kept for this browser tab only: closing it forgets the token. */
const STORE = "rpde.status-token";

const BUDGETS: Readonly<Record<string, string>> = {
  embed_query: "Reading searches",
  rerank: "Refining results",
  embed_delta: "Reading new papers",
  deep: "Deep Search",
  reserve: "Reserve",
};

/** `/status`: free-tier usage and the daily paper collection, for whoever runs the site. */
export function StatusRoute() {
  const [token, setToken] = useState(() => sessionStorage.getItem(STORE) ?? "");
  const queries = useQueryClient();
  const q = useQuery({
    queryKey: ["status"],
    queryFn: ({ signal }) => fetchStatus(token, signal),
    enabled: token !== "",
    retry: false,
    gcTime: 0,
  });
  useEffect(() => {
    document.title = "Status · RPDE";
  }, []);

  const signOut = () => {
    sessionStorage.removeItem(STORE);
    queries.removeQueries({ queryKey: ["status"] });
    setToken("");
  };
  const refusal = q.error instanceof StatusTokenError ? q.error.message : null;
  const refused = refusal !== null;
  useEffect(() => {
    if (refused) sessionStorage.removeItem(STORE);
  }, [refused]);

  if (token === "" || refused) {
    return (
      <TokenForm
        error={refusal}
        onToken={(t) => {
          sessionStorage.setItem(STORE, t);
          queries.removeQueries({ queryKey: ["status"] });
          setToken(t);
          // The same token again changes no state, so ask explicitly.
          if (t === token) void q.refetch();
        }}
      />
    );
  }
  return (
    <section className="max-w-3xl">
      <div className="flex flex-wrap items-baseline justify-between gap-4">
        <h1 className="display text-4xl font-medium">Status</h1>
        <p className="flex gap-5 text-sm">
          <button
            type="button"
            className="link cursor-pointer"
            disabled={q.isFetching}
            onClick={() => void q.refetch()}
          >
            {q.isFetching ? "Checking…" : "Check again"}
          </button>
          <button type="button" className="link cursor-pointer" onClick={signOut}>
            Forget token
          </button>
        </p>
      </div>
      {q.isError ? (
        <p role="alert" className="mt-6 text-warn">
          {q.error.message}
        </p>
      ) : q.data === undefined ? (
        <p className="mt-6 text-ink-soft">Reading the status…</p>
      ) : (
        <Report s={q.data} />
      )}
    </section>
  );
}

function TokenForm({ error, onToken }: { error: string | null; onToken: (t: string) => void }) {
  const submit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const t = String(new FormData(e.currentTarget).get("token") ?? "").trim();
    if (t !== "") onToken(t);
  };
  return (
    <section className="max-w-md">
      <h1 className="display text-4xl font-medium">Status</h1>
      <p className="mt-4 leading-relaxed text-ink-soft">
        This page is for whoever runs the site. Enter its status token; it is forgotten when you
        close this tab.
      </p>
      <form onSubmit={submit} className="mt-6">
        <label htmlFor="token" className="text-sm font-medium">
          Status token
        </label>
        <div className="mt-2 flex gap-3">
          <input
            id="token"
            name="token"
            type="password"
            autoComplete="off"
            required
            aria-describedby={error ? "token-error" : undefined}
            aria-invalid={error !== null}
            className="min-w-0 flex-1 border border-ink-faint bg-card px-3 py-2 font-mono text-sm"
          />
          <button type="submit" className="cursor-pointer bg-ink px-4 py-2 text-sm text-paper">
            Open
          </button>
        </div>
        {error && (
          <p id="token-error" role="alert" className="mt-3 text-sm text-warn">
            {error}
          </p>
        )}
      </form>
    </section>
  );
}

const when = (iso: string | null): string => {
  const t = iso === null ? Number.NaN : Date.parse(iso);
  return Number.isNaN(t)
    ? "never"
    : `${new Date(t).toISOString().slice(0, 16).replace("T", " ")} UTC`;
};
const count = (n: number): string => n.toLocaleString("en", { maximumFractionDigits: 0 });

function Report({ s }: { s: SiteStatus }) {
  const harvest = harvestState(s);
  const pending = Math.max(0, s.new_papers.waiting - s.new_papers.searchable_by_meaning);
  return (
    <>
      <Block title="Free AI allowance used today">
        <p className="text-sm text-ink-soft">
          In Cloudflare neurons. It starts again at 00:00 UTC. When a line is full, that feature
          stops for the day and search carries on without it.
        </p>
        <ul className="mt-5 space-y-4">
          {Object.entries(s.budgets).map(([k, b]) => (
            <Meter key={k} label={BUDGETS[k] ?? k} used={b.used} cap={b.cap} />
          ))}
        </ul>
      </Block>
      <Block title="Daily paper collection">
        <p className={harvest.ok ? "text-ink" : "font-medium text-warn"}>{harvest.text}</p>
        <Facts
          rows={[
            ["Collected up to", when(s.harvest.collected_to)],
            ["Last step", when(s.harvest.last_step_at)],
            ["New papers waiting for the weekly merge", count(s.new_papers.waiting)],
            [
              "Not yet searchable by meaning",
              `${count(pending)}${s.harvest.embedding_paused ? " (paused)" : ""}`,
            ],
          ]}
        />
      </Block>
      <Block title="Index">
        <Facts
          rows={[
            ["Version", s.index === null ? "unavailable" : String(s.index.version)],
            ["Papers", s.index === null ? "unavailable" : count(s.index.papers)],
            ["Built", when(s.index?.built_at ?? null)],
            ["Last weekly merge", when(s.last_merge?.at ?? null)],
          ]}
        />
      </Block>
    </>
  );
}

function Block({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mt-10 border-t border-ink pt-4">
      <h2 className="display mb-3 text-2xl font-medium">{title}</h2>
      {children}
    </section>
  );
}

function Meter({ label, used, cap }: { label: string; used: number; cap: number }) {
  const share = cap > 0 ? Math.min(1, used / cap) : 0;
  return (
    <li>
      <div className="flex justify-between gap-4 text-sm">
        <span>{label}</span>
        <span className="font-mono text-xs text-ink-faint">
          {count(used)} of {count(cap)}
        </span>
      </div>
      <div aria-hidden="true" className="mt-1.5 h-1.5 bg-rule">
        <div
          className={share >= 0.9 ? "h-full bg-accent" : "h-full bg-ink"}
          style={{ width: `${share * 100}%` }}
        />
      </div>
    </li>
  );
}

function Facts({ rows }: { rows: readonly (readonly [string, string])[] }) {
  return (
    <dl className="mt-3 divide-y divide-rule text-sm">
      {rows.map(([k, v]) => (
        <div key={k} className="flex flex-wrap justify-between gap-x-6 py-2">
          <dt className="text-ink-soft">{k}</dt>
          <dd className="font-mono text-xs leading-5">{v}</dd>
        </div>
      ))}
    </dl>
  );
}
