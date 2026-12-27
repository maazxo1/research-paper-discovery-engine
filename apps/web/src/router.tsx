import {
  createRootRoute,
  createRoute,
  createRouter,
  lazyRouteComponent,
  Outlet,
  type RouterHistory,
} from "@tanstack/react-router";
import { Shell } from "./components/Shell.js";
import { MAX_QUESTION } from "./lib/deep-api.js";
import { validateSearchState } from "./lib/search-api.js";
import { DataSources } from "./routes/DataSources.js";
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

const dataSources = createRoute({
  getParentRoute: () => root,
  path: "/about/data",
  component: DataSources,
});

const help = createRoute({
  getParentRoute: () => root,
  path: "/help",
  component: lazyRouteComponent(() => import("./routes/Help.js"), "HelpRoute"),
});

// For the operator only, so it is not in every visitor's download.
const status = createRoute({
  getParentRoute: () => root,
  path: "/status",
  component: lazyRouteComponent(() => import("./routes/Status.js"), "StatusRoute"),
});

const search = createRoute({
  getParentRoute: () => root,
  path: "/search",
  validateSearch: (raw: Record<string, unknown>) => validateSearchState(raw),
  component: SearchRoute,
});

// The visitor's saved papers (ADR-057): its own chunk.
const library = createRoute({
  getParentRoute: () => root,
  path: "/library",
  validateSearch: (raw: Record<string, unknown>): { c?: string } =>
    typeof raw.c === "string" && raw.c !== "" ? { c: raw.c.slice(0, 64) } : {},
  component: lazyRouteComponent(() => import("./routes/Library.js"), "LibraryRoute"),
});

// Deep Search (doc 16): its own chunk, for the few searches that need it.
const deep = createRoute({
  getParentRoute: () => root,
  path: "/deep",
  validateSearch: (raw: Record<string, unknown>): { q?: string } =>
    typeof raw.q === "string" && raw.q.trim() !== "" ? { q: raw.q.slice(0, MAX_QUESTION) } : {},
  component: lazyRouteComponent(() => import("./routes/Deep.js"), "DeepRoute"),
});

const routeTree = root.addChildren([
  home,
  search,
  deep,
  library,
  paper,
  read,
  graph,
  dataSources,
  help,
  status,
]);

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
