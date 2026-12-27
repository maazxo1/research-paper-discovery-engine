/**
 * Keeps the library in this browser (IndexedDB) and tells the page about changes (ADR-057).
 * Changes show at once and are written behind; other tabs read them again. Where storage is
 * blocked, the library lives until the tab is closed, and `persistent` is false.
 */
import {
  applyChange,
  type Change,
  type Collection,
  EMPTY,
  expiredMarkers,
  type Library,
  type SavedPaper,
} from "./library.js";

export interface LibrarySnapshot {
  readonly library: Library;
  /** False while the stored library is being read. */
  readonly ready: boolean;
  /** False when changes are lost with the tab. */
  readonly persistent: boolean;
}

export interface LibraryBackend {
  read(): Promise<{ papers: SavedPaper[]; collections: Collection[] }>;
  /** Writes all of `change` or none of it. */
  write(change: Change): Promise<void>;
  forget(papers: readonly string[], collections: readonly string[]): Promise<void>;
}

/** How tabs tell each other about a change. */
export interface Announcer {
  send(): void;
  onMessage(f: () => void): void;
}

export class LibraryStore {
  private snap: LibrarySnapshot = { library: EMPTY, ready: false, persistent: true };
  private readonly listeners = new Set<() => void>();
  private loading: Promise<void> | null = null;
  /** Writes run one after the other, so that the last change to a record is stored last. */
  private writes: Promise<void> = Promise.resolve();

  constructor(
    private readonly backend: LibraryBackend,
    private readonly announcer: Announcer | null = null,
    readonly now: () => number = Date.now,
  ) {
    announcer?.onMessage(() => void this.reload());
  }

  readonly getSnapshot = (): LibrarySnapshot => this.snap;

  /** Starts reading the stored library with the first listener. */
  readonly subscribe = (f: () => void): (() => void) => {
    this.listeners.add(f);
    void this.load();
    return () => this.listeners.delete(f);
  };

  load(): Promise<void> {
    this.loading ??= this.read().then(async () => {
      const old = expiredMarkers(this.snap.library, this.now());
      if (old.papers.length + old.collections.length > 0) {
        await this.backend.forget(old.papers, old.collections).catch(() => {});
      }
    });
    return this.loading;
  }

  /**
   * Applies what `change` makes of the current library. Throws what `change` throws
   * (`LibraryError`); a failed write only marks the library as not persistent.
   */
  async update(change: (lib: Library, now: number) => Change): Promise<void> {
    await this.load();
    const c = change(this.snap.library, this.now());
    if ((c.papers?.length ?? 0) + (c.collections?.length ?? 0) === 0) return;
    this.set({ library: applyChange(this.snap.library, c) });
    this.writes = this.writes.then(async () => {
      try {
        await this.backend.write(c);
        this.announcer?.send();
      } catch (e) {
        console.warn("the library could not be stored", e);
        this.set({ persistent: false });
      }
    });
    return this.writes;
  }

  private async read(): Promise<void> {
    try {
      const { papers, collections } = await this.backend.read();
      this.set({
        library: applyChange(EMPTY, { papers, collections }),
        ready: true,
      });
    } catch (e) {
      console.warn("the library could not be read", e);
      this.set({ ready: true, persistent: false });
    }
  }

  /** Another tab changed something. Without storage there is nothing to read again. */
  private async reload(): Promise<void> {
    if (this.loading === null || !this.snap.persistent) return;
    await this.loading;
    await this.writes;
    await this.read();
  }

  private set(part: Partial<LibrarySnapshot>): void {
    this.snap = { ...this.snap, ...part };
    for (const f of this.listeners) f();
  }
}

const DB = "rpde-library";
const PAPERS = "papers";
const COLLECTIONS = "collections";

const result = <T>(r: IDBRequest<T>): Promise<T> =>
  new Promise((ok, fail) => {
    r.onsuccess = () => ok(r.result);
    r.onerror = () => fail(r.error);
  });

const finished = (t: IDBTransaction): Promise<void> =>
  new Promise((ok, fail) => {
    t.oncomplete = () => ok();
    t.onabort = () => fail(t.error ?? new Error("the transaction was aborted"));
  });

export function indexedDbBackend(): LibraryBackend {
  let opened: Promise<IDBDatabase> | null = null;
  const open = (): Promise<IDBDatabase> => {
    opened ??= new Promise<IDBDatabase>((ok, fail) => {
      const r = indexedDB.open(DB, 1); // throws where storage is blocked: rejects the promise
      r.onupgradeneeded = () => {
        r.result.createObjectStore(PAPERS, { keyPath: "key" });
        r.result.createObjectStore(COLLECTIONS, { keyPath: "id" });
      };
      r.onsuccess = () => {
        const db = r.result;
        const lost = () => {
          db.close();
          opened = null;
        };
        db.onversionchange = lost; // a newer page wants to upgrade the database
        db.onclose = lost;
        ok(db);
      };
      r.onerror = () => fail(r.error);
    }).catch((e: unknown) => {
      opened = null;
      throw e;
    });
    return opened;
  };
  const writing = async (f: (papers: IDBObjectStore, collections: IDBObjectStore) => void) => {
    const t = (await open()).transaction([PAPERS, COLLECTIONS], "readwrite");
    const done = finished(t);
    f(t.objectStore(PAPERS), t.objectStore(COLLECTIONS));
    await done;
  };
  return {
    async read() {
      const t = (await open()).transaction([PAPERS, COLLECTIONS]);
      const [papers, collections] = await Promise.all([
        result<SavedPaper[]>(t.objectStore(PAPERS).getAll()),
        result<Collection[]>(t.objectStore(COLLECTIONS).getAll()),
      ]);
      return { papers, collections };
    },
    write: (c) =>
      writing((papers, collections) => {
        for (const p of c.papers ?? []) papers.put(p);
        for (const x of c.collections ?? []) collections.put(x);
      }),
    forget: (ps, cs) =>
      writing((papers, collections) => {
        for (const k of ps) papers.delete(k);
        for (const id of cs) collections.delete(id);
      }),
  };
}

export function broadcastAnnouncer(): Announcer | null {
  if (typeof BroadcastChannel === "undefined") return null;
  const channel = new BroadcastChannel(DB);
  return {
    send: () => channel.postMessage(null),
    onMessage: (f) => channel.addEventListener("message", f),
  };
}
