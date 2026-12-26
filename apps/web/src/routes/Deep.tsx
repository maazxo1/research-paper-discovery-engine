import { skipToken, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate, useSearch } from "@tanstack/react-router";
import { type FormEvent, useEffect, useState } from "react";
import { ReorderableList } from "../components/ReorderableList.js";
import { ResultItem } from "../components/ResultItem.js";
import { useIndexClient, useSearchApi } from "../context.js";
import { httpDeepApi, MAX_QUESTION, MIN_QUESTION } from "../lib/deep-api.js";
import { cancelDeep, type DeepRun, deepKey, startDeep } from "../lib/deep-runs.js";
import { type DeepState, gradeLabel, progressText } from "../lib/deep-search.js";

const api = httpDeepApi();

/**
 * `/deep`: a slower, wider search for questions where a missed paper matters (doc 16). It never
 * starts from the URL alone, because a visitor has only a few runs a day.
 */
export function DeepRoute() {
  const { q = "" } = useSearch({ from: "/deep" });
  const navigate = useNavigate();
  const queries = useQueryClient();
  const search = useSearchApi();
  const getClient = useIndexClient();
  const [text, setText] = useState(q);
  useEffect(() => setText(q), [q]);
  useEffect(() => {
    document.title = q === "" ? "Deep Search · RPDE" : `${q} · Deep Search · RPDE`;
  }, [q]);

  // Filled by startDeep; nothing to fetch.
  const run = useQuery<DeepRun>({ queryKey: deepKey(q), queryFn: skipToken }).data;
  const running = run?.status === "running";

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (running) return cancelDeep(q);
    const question = text.trim().replace(/\s+/g, " ");
    if (question.length < MIN_QUESTION) return;
    void navigate({ to: "/deep", search: { q: question } });
    void startDeep(queries, { api, search, getClient }, question);
  };

  return (
    <section className="max-w-4xl">
      <h1 className="display text-4xl font-medium">Deep Search</h1>
      <p className="mt-3 max-w-[62ch] leading-relaxed text-ink-soft">
        For questions where missing a paper matters. It asks your question in several ways, follows
        citations and reads the abstracts of the best candidates. A run takes up to a minute and
        downloads about 15 MB. You have three a day.
      </p>
      <form onSubmit={submit} className="mt-7">
        <label htmlFor="question" className="smallcaps text-ink-soft">
          Your question
        </label>
        <textarea
          id="question"
          rows={2}
          required
          minLength={MIN_QUESTION}
          maxLength={MAX_QUESTION}
          readOnly={running}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Which methods reduce hallucination in summarisation, and how are they evaluated?"
          className="mt-2 block w-full resize-y border-b-2 border-ink bg-transparent py-2 text-lg leading-snug outline-none placeholder:text-ink-faint/70 focus:border-accent"
        />
        <button
          type="submit"
          className="mt-4 min-h-11 cursor-pointer bg-ink px-5 py-2 text-sm text-paper transition-colors hover:bg-accent-deep"
        >
          {running ? "Stop" : run === undefined ? "Start Deep Search" : "Search again"}
        </button>
      </form>
      <div className="mt-10">{run !== undefined && <Run run={run} q={q} />}</div>
    </section>
  );
}

function Run({ run, q }: { run: DeepRun; q: string }) {
  const { state } = run;
  const status =
    run.status === "cancelled"
      ? "Stopped. These are the papers found so far."
      : state !== null && run.status !== "failed"
        ? progressText(state)
        : "";
  return (
    <div aria-busy={run.status === "running"}>
      <div className="border-b border-ink pb-3">
        <output aria-live="polite" className="display block text-xl font-medium">
          {status}
        </output>
        {run.error !== null && (
          <p role="alert" className="text-warn">
            {run.error}{" "}
            <Link to="/search" search={{ q }} className="link">
              Use the standard search
            </Link>
          </p>
        )}
        {state !== null && state.queries.length > 0 && <Wordings state={state} />}
      </div>
      {state !== null && <Papers state={state} finished={run.status !== "running"} />}
    </div>
  );
}

function Wordings({ state }: { state: DeepState }) {
  return (
    <div className="mt-3 text-sm text-ink-soft">
      <h2 className="smallcaps text-ink-faint">Also searched</h2>
      <ul className="mt-1 flex flex-wrap gap-x-5 gap-y-1">
        {state.queries.map((q) => (
          <li key={q}>
            <Link to="/search" search={{ q }} className="link inline-flex min-h-6 items-center">
              {q}
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Papers({ state, finished }: { state: DeepState; finished: boolean }) {
  return (
    <>
      {state.notes.length > 0 && (
        <ul className="mt-4 space-y-1 border-l-2 border-accent/60 pl-3 text-sm text-ink-soft">
          {state.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
      {state.rows.length > 0 ? (
        <ReorderableList
          className="mt-2 divide-y divide-rule/70"
          orderKey={state.rows.map((r) => r.hit.doc).join(",")}
        >
          {state.rows.map((r, i) => (
            <ResultItem
              key={r.hit.doc}
              hit={r.hit}
              terms={state.terms}
              i={i}
              grade={gradeLabel(r.score)}
              reason={r.reason}
            />
          ))}
        </ReorderableList>
      ) : (
        finished && (
          <p className="mt-8 text-ink-soft">
            No matching papers were found. Try a broader question, or name the task or method.
          </p>
        )
      )}
      {finished && state.dropped > 0 && (
        <p className="mt-6 text-sm text-ink-faint">
          {state.dropped} {state.dropped === 1 ? "paper" : "papers"} judged unrelated{" "}
          {state.dropped === 1 ? "is" : "are"} left out.
        </p>
      )}
    </>
  );
}
