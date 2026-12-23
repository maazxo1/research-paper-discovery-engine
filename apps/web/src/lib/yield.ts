/**
 * Gives the main thread back to the browser before more work: pending input, rendering and
 * paint run first. Uses `scheduler.yield()` where available (Chrome 129+), which resumes ahead
 * of other queued tasks, and a macrotask otherwise.
 * See https://web.dev/articles/optimize-long-tasks.
 */
export function yieldToMain(): Promise<void> {
  const s = (globalThis as { scheduler?: { yield?: () => Promise<void> } }).scheduler;
  if (typeof s?.yield === "function") return s.yield();
  return new Promise((resolve) => setTimeout(resolve, 0));
}
