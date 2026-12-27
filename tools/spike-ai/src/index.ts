/**
 * Phase-0 spikes 04 and 05: call Workers AI exactly as the search path will, and return
 * everything the response says about cost (usage fields) plus timings and vectors.
 * POST /embed  {model, texts, field?, instruction?, full?}   POST /rerank {query, contexts}
 */
interface Env {
  AI: Ai;
}

const MODELS: Record<string, string> = {
  "bge-m3": "@cf/baai/bge-m3",
  "qwen3-0.6b": "@cf/qwen/qwen3-embedding-0.6b",
  embeddinggemma: "@cf/google/embeddinggemma-300m",
  "bge-reranker-base": "@cf/baai/bge-reranker-base",
};

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

// Everything except the (large) vectors, so we can see usage/neuron fields whatever they are called.
function describe(out: unknown): unknown {
  if (out === null || typeof out !== "object") return out;
  return Object.fromEntries(
    Object.entries(out).map(([k, v]) =>
      Array.isArray(v) ? [k, `array(${v.length})`] : [k, describe(v)],
    ),
  );
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    if (req.method !== "POST") return json({ error: "POST only" }, 405);
    try {
      const body = (await req.json()) as Record<string, unknown>;
      const model = MODELS[String(body.model ?? "")];
      if (!model) return json({ error: `unknown model; one of ${Object.keys(MODELS)}` }, 400);
      const t = Date.now();

      if (url.pathname === "/embed") {
        const texts = body.texts as string[];
        // Instruction-aware models (Qwen3) take `queries` (instruction applied) or
        // `documents` (none); `text` is the documents alias. Default: `text`.
        const field = String(body.field ?? "text");
        if (!["text", "documents", "queries"].includes(field)) {
          return json({ error: "field must be text, documents or queries" }, 400);
        }
        const input: Record<string, unknown> = { [field]: texts };
        if (typeof body.instruction === "string") input.instruction = body.instruction;
        const out = (await env.AI.run(
          model as Parameters<Ai["run"]>[0],
          input as never,
          {
            returnRawResponse: false,
          } as never,
        )) as { data?: number[][]; shape?: number[] };
        return json({
          model,
          n: texts.length,
          ms: Date.now() - t,
          meta: describe(out),
          dims: out.data?.[0]?.length,
          ...(body.full ? { data: out.data } : { head: out.data?.[0]?.slice(0, 4) }),
        });
      }
      if (url.pathname === "/rerank") {
        const contexts = (body.contexts as string[]).map((text) => ({ text }));
        const out = await env.AI.run(
          model as Parameters<Ai["run"]>[0],
          {
            query: body.query,
            contexts,
          } as never,
        );
        return json({ model, n: contexts.length, ms: Date.now() - t, meta: describe(out), out });
      }
      return json({ error: "unknown route" }, 404);
    } catch (e) {
      console.error(e);
      return json({ error: "internal error, see the Worker's log" }, 500);
    }
  },
} satisfies ExportedHandler<Env>;
