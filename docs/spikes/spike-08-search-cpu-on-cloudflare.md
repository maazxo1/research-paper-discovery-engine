# Spike 08: search CPU on Cloudflare (Phase 2 exit diagnosis)

**Date:** 2026-12-23. **Status:** diagnosis done; the fix needs a design decision (see "Options").

## Why

The Phase 2 exit check (`docs/results/cloudflare-exit-check.md`) failed: Worker CPU p50 20 ms and p99 66–73 ms against the 10 ms Workers Free limit, and 156–197 of 400 sequential searches failed. Phase 0 had estimated about 7–8 ms (spike 01 compute, measured on this PC, plus spike 02b reads).

## What failed

Every failure was Cloudflare **error 1102 (Worker exceeded resource limits)**, returned as `503` with the plain-text body `error code: 1102`. `wrangler tail` reports the matching outcome `exceededCpu`. Failures cluster in the second pass. That fits a spiral: an isolate that goes over the limit is killed, the next search lands on a fresh isolate, which must load the manifest, centroids and feature chunks as well, so it also goes over.

## Step 1: fix what profiling found on this PC (commit `1e91cdc`)

`tools/eval-runner/src/profile.ts` times each stage of the served path over the real index, held in memory:

| Compute per search (this PC) | Before | After |
|---|---|---|
| Warm isolate, p50 / p99 | 6.6 / 8.6 ms | 3.6 / 7.0 ms |
| Fresh isolate, p50 / p99 | 14.9 / 20.8 ms | 4.8 / 8.8 ms |

The fixes:
- **Lexical:** a histogram top-k, and no wasted early-stop passes.
- **Accumulators:** pooled per isolate.
- **Hot-set files:** feature chunks and centroids stored raw.

Search quality is unchanged. Cloudflare barely moved, though: CPU p50 stayed at 20 ms and 156 searches still failed.

## Step 2: CPU per stage on Cloudflare

`tools/spike-cpu` is a throwaway Worker. It serves the same index and runs one stage per request, so `wrangler tail` gives each stage's own `cpuTime`; the query vectors come from the client, with no Workers AI calls. Results are in `data/spike-cpu-stages.json`. The tail drops many events, so the samples are small (n = 3–14 per stage), but they are consistent:

| Stage (Cloudflare `cpuTime`, p50) | ms |
|---|---|
| Parse the query (request JSON, tokenizer, plan) | 2 |
| Only receive the search's pack and cluster files (~1.2 MB, no scoring) | 5 |
| Lexical engine (its reads plus scoring) | 11 |
| Dense engine (its reads plus scoring) | 3 |
| Both, as the route runs them | 15 |

Two conclusions:
1. **Receiving asset bytes costs about 3.5–4 ms per MB.** That matches spike 02.
2. **Compute runs about 3× slower than on this PC.**

The full route also embeds the query, runs D1 and Hono, and builds JSON. So 15–20 ms is the real cost of server-side quick search at this index size.

The Worker bundle is 946 KiB, of which **zod is 834 KB of input**. It is used only for the manifest schema and the query parameters. Startup is 51 ms (35 ms for the diagnosis Worker). Fresh-isolate requests (`/d/open`) failed 4 of 15 times.

## Step 3: what server-side tuning can buy

`tools/eval-runner/src/sweep.ts` (data: `data/serving-budget-sweep.json`) changes one knob at a time, measured on LitSearch. **LitSearch is test-only, so any setting chosen from this table must be reported as tuned on it.**

| Setting | R@20 | nDCG@10 | KB p50 | Postings p50 |
|---|---|---|---|---|
| Production (12 terms, 2 tails, 200k budget) | 0.632 | 0.442 | 1,555 | 57,815 |
| No tails | 0.626 | 0.440 | 1,311 | 47,798 |
| Work budget 30k | 0.629 | 0.431 | 1,317 | 30,231 |
| 8 terms, no tails, 30k | 0.645 | 0.436 | 1,214 | 30,052 |
| 6 terms, no tails, 20k, dense 400 KB | 0.620 | 0.404 | 923 | 20,138 |

Even the most aggressive row receives about 0.9 MB (about 3.5 ms on Cloudflare) and still scores about 20k postings (about 6 ms at the measured 3× slowdown). Add the parse and the rest of the route, and it still lands around 10–12 ms, while nDCG@10 drops by 0.04. **Tuning alone cannot meet a 9 ms p99 on Workers Free at this index size, and 1M papers would make it worse.**

## Options

**A. Retrieval in the browser (recommended).**
- The browser runs the same `@rpde/search` engines over the same static files, through `fetchSource` (already used for paper pages, ADR-025). Static-asset requests are free and unlimited, and the user's CPU has no 10 ms limit.
- The Worker keeps what needs secrets or bindings: the query embedding (Workers AI and the neuron budget), the D1 delta search, and rate limits.
- Expected Worker CPU per search: about 2–4 ms.
- Quality is unchanged: same engines, same budgets.
- **Cost:** about 1.2–1.5 MB downloaded per new search on the user's device. That is cached by the browser and the CDN, so repeated terms are free.
- `GET /v1/search` stays for API clients, with a smaller, documented read budget.

**B. Server-side only, with reduced budgets.** This lowers quality, as the table shows, and probably still fails the 10 ms limit at p99, so it doesn't fix the problem.

**C. Hybrid.** The browser does retrieval when it can, and the server does a reduced-budget search otherwise (API clients, no JavaScript). In practice this is A plus B's reduced budgets for the API path.

## Regardless of the option

- Replace zod with a small hand-written validator, or `zod/mini`, to cut bundle size and fresh-isolate start-up.
- Keep `tools/spike-cpu` until the chosen fix is measured, then delete the Worker `rpde-spike-cpu`.
