/**
 * Where finished index files go. Files are written as soon as they are built (the 1M index is
 * ~2 GB and never held in memory), so every per-file gate runs here, on the way out.
 */
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { MAX_FILE_BYTES, MAX_FILES, openFile, readHeader } from "@rpde/index-format";

export interface OutFile {
  readonly path: string;
  readonly bytes: Uint8Array;
}

export interface FileSink {
  write(file: OutFile): void;
  /** Reads back a file written earlier (the read-back gates). */
  read(path: string): Uint8Array;
}

export class MemorySink implements FileSink {
  readonly files: OutFile[] = [];
  private readonly byPath = new Map<string, Uint8Array>();

  write(file: OutFile): void {
    this.files.push(file);
    this.byPath.set(file.path, file.bytes);
  }

  read(path: string): Uint8Array {
    const b = this.byPath.get(path);
    if (b === undefined) throw new Error(`no file ${path}`);
    return b;
  }
}

/** Writes under `root`; the caller publishes or deletes that directory as a whole. */
export class DiskSink implements FileSink {
  private readonly dirs = new Set<string>();

  constructor(private readonly root: string) {}

  write(file: OutFile): void {
    const to = join(this.root, file.path);
    const dir = dirname(to);
    if (!this.dirs.has(dir)) {
      mkdirSync(dir, { recursive: true });
      this.dirs.add(dir);
    }
    writeFileSync(to, file.bytes);
  }

  read(path: string): Uint8Array {
    return readFileSync(join(this.root, path));
  }
}

const sha256 = (b: Uint8Array | string): string => createHash("sha256").update(b).digest("hex");

function treeHash(entries: Iterable<readonly [path: string, sha: string]>): string {
  const lines = [...entries]
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([path, sha]) => `${path}\0${sha}\n`);
  return sha256(lines.join(""));
}

/** Hash of the sorted `(path, sha256)` list: one value that changes if any file changes. */
export function sha256Tree(files: readonly OutFile[]): string {
  return treeHash(files.map((f) => [f.path, sha256(f.bytes)] as const));
}

/** The sink used by the builder: checks, hashes and counts every file it passes on. */
export class CheckedSink implements FileSink {
  readonly failures: string[] = [];
  readonly bytesByDir: Record<string, number> = {};
  bytes = 0;
  largest = { path: "", bytes: 0 };
  private readonly hashes = new Map<string, string>();

  constructor(private readonly inner: FileSink) {}

  get count(): number {
    return this.hashes.size;
  }

  get sha256Tree(): string {
    return treeHash(this.hashes);
  }

  write(file: OutFile): void {
    const { path, bytes } = file;
    if (this.hashes.has(path)) this.failures.push(`duplicate path ${path}`);
    if (bytes.length > MAX_FILE_BYTES) this.failures.push(`${path}: ${bytes.length} B > 20 MiB`);
    if (path.endsWith(".bin")) {
      // Checksums: re-open every binary file exactly as a browser would (verify on).
      try {
        openFile(bytes, readHeader(bytes).kind, { verify: true });
      } catch (e) {
        this.failures.push(`${path}: ${(e as Error).message}`);
      }
    }
    this.hashes.set(path, sha256(bytes));
    this.bytes += bytes.length;
    const dir = path.split("/")[2] ?? "";
    this.bytesByDir[dir] = (this.bytesByDir[dir] ?? 0) + bytes.length;
    if (bytes.length > this.largest.bytes) this.largest = { path, bytes: bytes.length };
    this.inner.write(file);
  }

  read(path: string): Uint8Array {
    return this.inner.read(path);
  }

  /** Per-file failures plus the file-count limit (`extra`: files written outside the sink). */
  gate(extra: number): string[] {
    const n = this.count + extra;
    return n > MAX_FILES ? [...this.failures, `${n} files > ${MAX_FILES}`] : this.failures;
  }
}
