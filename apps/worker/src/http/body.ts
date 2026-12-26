import type * as z from "zod/mini";
import { ProblemError } from "./problem.js";

/** Reads a JSON request body of at most `maxChars`, checked against `schema`; 400 otherwise. */
export async function readJson<T extends z.ZodMiniType>(
  req: { text(): Promise<string> },
  schema: T,
  maxChars: number,
): Promise<z.infer<T>> {
  const text = await req.text();
  if (text.length > maxChars) {
    throw new ProblemError("validation-error", `body: at most ${maxChars} characters`);
  }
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
