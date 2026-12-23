/**
 * An ordered list whose rows can change order in place (the cross-encoder refinement of a
 * results page). When `orderKey` changes to another order of the same rows:
 *
 * - **Focus stays put.** React moves keyed rows with `insertBefore`, and a moved element loses
 *   focus. The element focused before the update is captured in `getSnapshotBeforeUpdate`
 *   (the only hook that runs before React touches the DOM) and refocused, without scrolling,
 *   if the move dropped focus.
 * - **Rows glide (FLIP).** Each row's old offset is measured before the update and the row is
 *   animated from there to its new place, transform-only, so layout and scroll position do not
 *   move. With `prefers-reduced-motion: reduce` the rows simply swap.
 *
 * - **Entry animations do not replay.** A re-inserted row would restart its CSS entry
 *   animation; the list is marked `data-reordered` first, and styles.css turns it off there.
 *
 * Rows identify themselves with `data-flip-key`.
 */
import { Component, createRef, type ReactNode, type RefObject } from "react";

export const FLIP_MS = 320;

interface Props {
  readonly orderKey: string;
  readonly className?: string;
  readonly children: ReactNode;
}

interface Snapshot {
  readonly focused: HTMLElement | null;
  readonly tops: ReadonlyMap<string, number>;
}

function rowTops(list: HTMLElement): Map<string, number> {
  const tops = new Map<string, number>();
  for (const el of list.children) {
    const key = (el as HTMLElement).dataset.flipKey;
    if (key !== undefined) tops.set(key, (el as HTMLElement).offsetTop);
  }
  return tops;
}

/** Whether two comma-joined key lists hold the same keys (a reorder, not new rows). */
export function samePermutation(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  const sa = a.split(",").sort();
  const sb = b.split(",").sort();
  return sa.every((k, i) => k === sb[i]);
}

const reducedMotion = (): boolean =>
  typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

export class ReorderableList extends Component<Props> {
  private readonly list: RefObject<HTMLOListElement | null> = createRef();

  override getSnapshotBeforeUpdate(prev: Props): Snapshot | null {
    const list = this.list.current;
    if (list === null || prev.orderKey === this.props.orderKey) return null;
    if (!samePermutation(prev.orderKey, this.props.orderKey)) {
      // Other rows (a new search, another page): they enter with their normal animation.
      delete list.dataset.reordered;
      return null;
    }
    // Moved rows are re-inserted, which would replay their entry animation: switch it off
    // for this list from now on (styles.css), before React moves anything.
    list.dataset.reordered = "";
    const active = document.activeElement;
    return {
      focused: active instanceof HTMLElement && list.contains(active) ? active : null,
      tops: rowTops(list),
    };
  }

  override componentDidUpdate(_prev: Props, _state: unknown, snap: Snapshot | null): void {
    const list = this.list.current;
    if (snap === null || list === null) return;
    const { focused } = snap;
    if (focused?.isConnected && document.activeElement !== focused) {
      focused.focus({ preventScroll: true });
    }
    if (reducedMotion()) return;
    for (const el of list.children) {
      const row = el as HTMLElement;
      const key = row.dataset.flipKey;
      const before = key === undefined ? undefined : snap.tops.get(key);
      if (before === undefined) continue;
      const dy = before - row.offsetTop;
      if (dy === 0 || typeof row.animate !== "function") continue;
      row.animate([{ transform: `translateY(${dy}px)` }, { transform: "translateY(0)" }], {
        duration: FLIP_MS,
        easing: "cubic-bezier(0.2, 0.7, 0.2, 1)",
      });
    }
  }

  override render(): ReactNode {
    return (
      <ol ref={this.list} className={this.props.className}>
        {this.props.children}
      </ol>
    );
  }
}
