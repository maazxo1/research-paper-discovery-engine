/**
 * Per-isolate index state. Static assets are fixed for a deployed Worker version, so the
 * manifest is read once per isolate, and the hot set and block caches live as long as the
 * isolate does (doc 04 §2.3). A transient read failure is not cached; "no index deployed"
 * and an incompatible index are, because they cannot change without a new deploy.
 */
import {
  type AssetSource,
  fetchSource,
  HotSet,
  type IndexHandle,
  IndexUnavailableError,
  openIndex,
} from "@rpde/index-access";

/** The assets binding ignores the host; any origin works. */
const ASSET_ORIGIN = "https://assets.local";

export interface IndexState {
  readonly handle: IndexHandle;
  readonly source: AssetSource;
  readonly hot: HotSet;
}

let state: Promise<IndexState> | null = null;

export function assetSource(env: Env): AssetSource {
  return fetchSource({ fetch: (url) => env.ASSETS.fetch(url) }, ASSET_ORIGIN);
}

export function getIndex(env: Env): Promise<IndexState> {
  state ??= (async () => {
    const source = assetSource(env);
    const handle = await openIndex(source);
    return {
      handle,
      source,
      hot: new HotSet(handle, source),
    };
  })().catch((e: unknown) => {
    if (!(e instanceof IndexUnavailableError)) state = null;
    throw e;
  });
  return state;
}

/** The index state, or null when no compatible index is deployed. Other errors propagate. */
export async function tryGetIndex(env: Env): Promise<IndexState | null> {
  try {
    return await getIndex(env);
  } catch (e) {
    if (e instanceof IndexUnavailableError) return null;
    throw e;
  }
}

/** Tests only: forget the cached state (each test file may serve a different index). */
export function resetIndexState(): void {
  state = null;
}
