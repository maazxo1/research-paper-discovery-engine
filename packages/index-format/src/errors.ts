/**
 * Every malformed-input failure of a reader surfaces as a FormatError, whatever the
 * underlying cause (bad magic, checksum, truncated data, invalid UTF-8, out-of-range
 * offsets), so callers handle one error type and can degrade instead of crashing.
 */
export class FormatError extends Error {
  override readonly name = "FormatError";
}

/** Run a decode step and convert any low-level error into a FormatError. */
export function guard<T>(what: string, fn: () => T): T {
  try {
    return fn();
  } catch (e) {
    if (e instanceof FormatError) throw e;
    throw new FormatError(`${what}: ${e instanceof Error ? e.message : String(e)}`);
  }
}

export function check(cond: boolean, msg: string): asserts cond {
  if (!cond) throw new FormatError(msg);
}
