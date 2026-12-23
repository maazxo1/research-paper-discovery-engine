# Split search in a real browser (ADR-031)

Measured on 2026-12-23 with `apps/web/e2e/live.spec.ts` (Playwright, desktop Chrome) against the deployed site (https://rpde.maazmalikmm7.workers.dev, index v1, ~99k papers). Network: Chrome DevTools "4G"-like throttling (20 Mbit/s down, 5 Mbit/s up, 70 ms RTT). Two consecutive runs right after a deploy.

| Check | Run 1 | Run 2 | Gate |
|---|---|---|---|
| First search in a fresh browser, median of 5 queries | 1,039 ms | 1,044 ms | ≤ 1,500 ms |
| Same search again after a page reload, median | 182 ms | 190 ms | ≤ 400 ms |
| Most script time in any frame, CPU slowed 4× | 29 ms | 35 ms | ≤ 50 ms |
| Most style/layout/paint time in any frame, CPU slowed 4× | 50 ms | 58 ms | reported |

"First search" is from pressing Enter on the home page (manifest and centroids already prefetched while the page was idle) until the first result of the final answer is on screen; the browser cache is empty, so every index file and card block is downloaded. "Repeat" reloads the page and searches again: index files come from the HTTP cache (immutable per index version) and the query vector from its 24 h private cache, so only the rank call goes to the Worker.

## What changed to get here

The first run of these checks failed: first search 1.72 s, long tasks 52–83 ms. Each fix below was made after measuring where the time went (request waterfall, CPU profile, DevTools trace, Long Animation Frames):

| Finding | Fix | Effect |
|---|---|---|
| 40% of a first search's bytes (~980 KB) were six 512-card blocks fetched together, and the page waited for all of them | Progressive results: the block holding the top result is read first and alone, rows appear as their block arrives (fixed-height placeholders, `aria-busy`) | first search 1.72 s → 1.04 s |
| One search in 400 took 26 s: a single stalled static-file read | Hedged index reads: a second request after 1.5 s, first answer wins, 8 s limit (`hedgedFetcher`) | slowest of 400 searches 26 s → 2.4 s |
| Every progressive update re-rendered all 20 rows and re-ran highlighting | Rows memoized on what they display; results rendered from a deferred value (interruptible) | React script per update 6–12 ms at 4× |
| Rows below the fold were styled, laid out and painted | `content-visibility: auto` with a reserved size on result rows | largest render frame 160 ms → 110–127 ms |
| Submitting a search ran the page change and the start of the search in one event task | `startTransition` for the navigation; the search yields to the main thread (`scheduler.yield`) before it starts | submit script 71 ms → 39 ms (4× CPU) |
| One run hung: a page from the previous deploy asked for a bundle the new deploy had removed, and the SPA fallback returned HTML | Each deploy keeps the hashed bundles of the two previous builds; the page reloads once if its script fails to load | two runs right after a deploy: no failures |

Two measurement errors were also corrected: Playwright's tracing (DOM snapshots) and its role-based locators run on the page's main thread and were being counted as the app's long tasks. The speed tests now run without tracing and wait with a cheap DOM check.

## What the numbers say about ADR-031

Retrieval in the browser does not block the page: the search engines' scoring shows up as one ~24 ms script slice at 4× CPU (≈ 6 ms at normal speed), inside the 50 ms budget. The remaining slow frames are rendering the results page (style, layout, paint of ~800 elements on a 4× slowed CPU), which any design that shows these results would pay; it is reported here, not gated. Worker CPU per search is in [cloudflare-exit-check.md](cloudflare-exit-check.md).
