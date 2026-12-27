/**
 * Per-isolate index state. Static assets are fixed for a deployed Worker version, so the
 * manifest is read once per isolate, and the hot set and block caches live as long as the
 * isolate does (doc 04 §2.3). A transient read failure is not cached; "no index deployed"
 * and an incompatible index are, because they cannot change without a new deploy.
 */

import { env as workerEnv } from "cloudflare:workers";
import {
  type AssetSource,
  fetchSource,
  HotSet,
  type IndexHandle,
  IndexUnavailableError,
  openIndex,
} from "@rpde/index-access";
import { BUNDLED } from "#bundled-index";

/** The assets binding ignores the host; any origin works. */
const ASSET_ORIGIN = "https://assets.local";

export interface IndexState {
  readonly handle: IndexHandle;
  readonly source: AssetSource;
  readonly hot: HotSet;
}

let state: Promise<IndexState> | null = null;

export function assetSource(env: Env): AssetSource {
  return bundledFirst(
    BUNDLED,
    fetchSource({ fetch: (url) => env.ASSETS.fetch(url) }, ASSET_ORIGIN),
  );
}

/** Answers from the files packed into the Worker; other paths go to `assets`. */
export function bundledFirst(
  files: Readonly<Record<string, ArrayBuffer>>,
  assets: AssetSource,
): AssetSource {
  return {
    get: async (path) => {
      const packed = files[path];
      return packed === undefined ? assets.get(path) : new Uint8Array(packed);
    },
  };
}

/**
 * Opens the index while the Worker starts, when its files are packed in (ADR-052). Reading 4 MB
 * from the static assets cost the first searches of an isolate 13–21 ms of their 10 ms.
 * Must stay free of I/O: global scope allows none, so only packed files may be touched.
 * Null when nothing is packed (tests, local development).
 */
export async function preloadIndex(): Promise<IndexState | null> {
  if (Object.keys(BUNDLED).length === 0) return null;
  const idx = await getIndex(workerEnv as Env);
  await Promise.all([idx.hot.loadFeatures(), idx.hot.loadModel()]);
  return idx;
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
