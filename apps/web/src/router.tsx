import {
  createRootRoute,
  createRoute,
  createRouter,
  lazyRouteComponent,
  Outlet,
  type RouterHistory,
} from "@tanstack/react-router";
import { Shell } from "./components/Shell.js";
import { validateSearchState } from "./lib/search-api.js";
import { Home } from "./routes/Home.js";
import { PaperRoute } from "./routes/Paper.js";
import { ReadRoute } from "./routes/Read.js";
import { SearchRoute } from "./routes/Search.js";

const root = createRootRoute({
  component: () => (
    <Shell>
      <Outlet />
    </Shell>
  ),
  notFoundComponent: () => (
    <section className="max-w-2xl">
      <p className="smallcaps text-accent">404</p>
      <h1 className="display mt-3 text-4xl font-medium">There's nothing on this shelf.</h1>
    </section>
  ),
});

const home = createRoute({ getParentRoute: () => root, path: "/", component: Home });
// Splat: DOI keys contain slashes (`/p/doi:10.1145/abc`).
const paper = createRoute({ getParentRoute: () => root, path: "/p/$", component: PaperRoute });
// Forwards to the paper's full text (an open-access copy or the publisher's page).
const read = createRoute({ getParentRoute: () => root, path: "/read/$", component: ReadRoute });

// The citation map is its own chunk (d3-force and canvas drawing): loaded on first visit.
const graph = createRoute({
  getParentRoute: () => root,
  path: "/graph/$",
  component: lazyRouteComponent(() => import("./routes/Graph.js"), "GraphRoute"),
});

const search = createRoute({
  getParentRoute: () => root,
  path: "/search",
  validateSearch: (raw: Record<string, unknown>) => validateSearchState(raw),
  component: SearchRoute,
});

const routeTree = root.addChildren([home, search, paper, read, graph]);

export function makeRouter(history?: RouterHistory) {
  return createRouter({
    routeTree,
    ...(history ? { history } : {}),
    defaultPreload: "intent",
    // Readable, shareable paper URLs: /p/oa:W123 rather than /p/oa%3AW123.
    pathParamsAllowedCharacters: [":"],
  });
}

declare module "@tanstack/react-router" {
  interface Register {
    router: ReturnType<typeof makeRouter>;
  }
}
