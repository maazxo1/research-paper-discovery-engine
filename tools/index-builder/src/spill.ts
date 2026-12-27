/**
 * Temporary storage for the external (blocked, sort-based) steps of the build: named blobs
 * that are appended to, read back whole, then dropped. Tests and small corpora use memory;
 * the CLI uses a directory, so the working set stays bounded whatever the corpus size.
 */
import { appendFileSync, mkdirSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";

export interface Spill {
  /** Appends a copy of `bytes` to the blob. */
  append(name: string, bytes: Uint8Array): void;
  /** The whole blob, alone in its own buffer (offset 0); empty when nothing was appended. */
  read(name: string): Uint8Array<ArrayBuffer>;
  drop(name: string): void;
  /** Removes everything; the spill cannot be used afterwards. */
  close(): void;
}

export class MemorySpill implements Spill {
  private readonly blobs = new Map<string, Uint8Array[]>();

  append(name: string, bytes: Uint8Array): void {
    const parts = this.blobs.get(name);
    if (parts === undefined) this.blobs.set(name, [bytes.slice()]);
    else parts.push(bytes.slice());
  }

  read(name: string): Uint8Array<ArrayBuffer> {
    const parts = this.blobs.get(name) ?? [];
    const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
    let at = 0;
    for (const p of parts) {
      out.set(p, at);
      at += p.length;
    }
    return out;
  }

  drop(name: string): void {
    this.blobs.delete(name);
  }

  close(): void {
    this.blobs.clear();
  }
}

export class DiskSpill implements Spill {
  private readonly names = new Set<string>();

  /** `dir` is created, owned and finally deleted by the spill: pass a fresh directory. */
  constructor(private readonly dir: string) {
    mkdirSync(dir, { recursive: true });
  }

  append(name: string, bytes: Uint8Array): void {
    this.names.add(name);
    appendFileSync(join(this.dir, name), bytes);
  }

  read(name: string): Uint8Array<ArrayBuffer> {
    if (!this.names.has(name)) return new Uint8Array(0);
    const buf = readFileSync(join(this.dir, name));
    // Small files come back as a view into a shared pool; those are copied out.
    if (buf.byteOffset === 0 && buf.buffer.byteLength === buf.length) {
      return new Uint8Array(buf.buffer);
    }
    return Uint8Array.from(buf);
  }

  drop(name: string): void {
    if (this.names.delete(name)) rmSync(join(this.dir, name), { force: true });
  }

  close(): void {
    this.names.clear();
    rmSync(this.dir, { recursive: true, force: true });
  }
}
