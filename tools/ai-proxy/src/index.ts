/** `POST {model, input}` → `{ms, out}` or `{error}`. For local evaluation only (ADR-058). */
interface Env {
  readonly AI: { run(model: string, input: unknown): Promise<unknown> };
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const { model, input } = (await req.json()) as { model: string; input: unknown };
    const t = Date.now();
    try {
      const out = await env.AI.run(model, input);
      return Response.json({ ms: Date.now() - t, out });
    } catch (e) {
      return Response.json({ error: String(e) }, { status: 502 });
    }
  },
};
