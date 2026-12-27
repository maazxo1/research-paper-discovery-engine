import type * as z from "zod/mini";
import { ProblemError } from "./problem.js";

/** Reads a JSON request body of at most `maxChars`, checked against `schema`; 400 otherwise. */
export async function readJson<T extends z.ZodMiniType>(
  req: { raw: Request },
  schema: T,
  maxChars: number,
): Promise<z.infer<T>> {
  const text = await readText(req.raw, maxChars);
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch {
    throw new ProblemError("validation-error", "body: not JSON");
  }
  const r = schema.safeParse(json);
  if (!r.success) {
    const i = r.error.issues[0];
    throw new ProblemError(
      "validation-error",
      `body.${i?.path.join(".") || ""}: ${i?.message ?? "invalid"}`,
    );
  }
  return r.data;
}

/**
 * The body as text, given up as soon as it is too long: a request may carry 100 MB, and a
 * Worker has 128 MB of memory. A character is at most 3 bytes of UTF-8 here.
 */
async function readText(req: Request, maxChars: number): Promise<string> {
  const tooLong = () =>
    new ProblemError("validation-error", `body: at most ${maxChars} characters`);
  const maxBytes = maxChars * 3;
  if (req.body === null) return "";
  // Our own pages always say how long the body is, and then the runtime's reader is the cheapest.
  const length = req.headers.get("content-length");
  if (length !== null) {
    if (!(Number(length) <= maxBytes)) throw tooLong();
    const text = await req.text();
    if (text.length > maxChars) throw tooLong();
    return text;
  }
  const decoder = new TextDecoder();
  let text = "";
  let bytes = 0;
  // Leaving the loop early cancels the stream.
  for await (const chunk of req.body as ReadableStream<Uint8Array>) {
    bytes += chunk.byteLength;
    if (bytes > maxBytes) throw tooLong();
    text += decoder.decode(chunk, { stream: true });
  }
  text += decoder.decode();
  if (text.length > maxChars) throw tooLong();
  return text;
}
