import "./styles.css";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { RouterProvider } from "@tanstack/react-router";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { defaultIndexClient, prefetchSearchIndex } from "./lib/index-client.js";
import { makeRouter } from "./router.js";

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
});
const router = makeRouter();

const el = document.getElementById("root");
if (el === null) throw new Error("#root is missing");
createRoot(el).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
);

// The app started: allow index.html's one-time reload on a failed script load again.
sessionStorage.removeItem("rpde-reload");

prefetchSearchIndex(defaultIndexClient);
