import { useRouter } from "@tanstack/react-router";
import { useEffect, useState } from "react";

/**
 * What a browser does after loading a new page, for the app's own page changes: keyboard focus
 * moves to the start of the content, and a screen reader hears the new page's title. Without it
 * focus stays on a link that is gone (WCAG 2.4.3).
 */
export function RouteFocus() {
  const router = useRouter();
  const [title, setTitle] = useState("");
  useEffect(() => {
    let left: Element | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const stopLeaving = router.subscribe("onBeforeNavigate", (e) => {
      if (e.pathChanged) left = document.activeElement;
    });
    const stopRendered = router.subscribe("onRendered", (e) => {
      if (!e.pathChanged || e.fromLocation === undefined) return;
      const main = document.getElementById("main");
      const now = document.activeElement;
      // A page that has put the focus somewhere itself keeps it.
      const placed = now !== left && now !== main && main?.contains(now);
      if (!placed) main?.focus({ preventScroll: true });
      // Some titles arrive with the data, so the last one within a moment is read out.
      clearTimeout(timer);
      timer = setTimeout(() => setTitle(document.title), 600);
    });
    return () => {
      stopLeaving();
      stopRendered();
      clearTimeout(timer);
    };
  }, [router]);
  return (
    <div role="status" className="sr-only">
      {title}
    </div>
  );
}
