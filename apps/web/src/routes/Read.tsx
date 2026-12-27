import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "@tanstack/react-router";
import { useEffect } from "react";
import { useIndexClient } from "../context.js";
import { displayTitle } from "../lib/display-text.js";
import { fullTextQuery } from "../lib/index-client.js";
import { Failure, NotFound } from "./Paper.js";

/**
 * `/read/{key}`: forwards to the paper's full text. Result cards do not carry the address (it
 * would add about a tenth to every search's download for links few people follow), so it is
 * read from the paper's record here. The entry is replaced, so Back returns to the results.
 */
export function ReadRoute() {
  const { _splat: key = "" } = useParams({ strict: false }) as { _splat?: string };
  const client = useIndexClient();
  const q = useQuery(fullTextQuery(client, key));
  const url = q.data?.link?.url;

  useEffect(() => {
    document.title = "Opening paper · RPDE";
    if (url !== undefined) window.location.replace(url);
  }, [url]);

  if (q.isError) return <Failure message={(q.error as Error).message} />;
  if (q.data === null) return <NotFound paperKey={key} />;
  const none = q.data !== undefined && q.data.link === null;
  return (
    <section className="max-w-2xl" aria-busy={!none}>
      <p className="smallcaps text-accent">{none ? "No full text" : "Opening the full paper"}</p>
      <h1 className="display mt-3 text-3xl leading-tight font-medium text-balance">
        {q.data ? displayTitle(q.data.title) : "One moment…"}
      </h1>
      <p className="mt-4 leading-relaxed text-ink-soft">
        {none ? (
          "We don't have an address for this paper's full text."
        ) : url !== undefined ? (
          <>
            If nothing happens,{" "}
            <a className="link" href={url}>
              open it yourself
            </a>
            .
          </>
        ) : (
          "Looking up where it can be read."
        )}
      </p>
      <p className="mt-6">
        <Link to="/p/$" params={{ _splat: key }} className="link">
          ← Paper details
        </Link>
      </p>
    </section>
  );
}
