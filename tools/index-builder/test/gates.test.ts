/** Gates that run on the way to the sink (sink.ts) and by reading the files back (readback.ts). */
import { MAX_FILE_BYTES, paths } from "@rpde/index-format";
import { describe, expect, it } from "vitest";
import { type BuildOptions, GateError, IndexBuilder } from "../src/build.js";
import { CheckedSink, type FileSink, MemorySink, type OutFile, sha256Tree } from "../src/sink.js";
import { MemorySpill } from "../src/spill.js";
import { fixtureCorpus } from "./fixture.js";

const OPTS: BuildOptions = {
  indexVersion: 3,
  builtAt: "2026-12-23T00:00:00Z",
  gitSha: "test",
  snapshot: "fixture",
  skipAnnGate: true,
};

/** Builds the fixture into a sink that returns `other` whenever `path` is read back. */
function buildSwapping(path: string, other: string): readonly string[] {
  const files = new MemorySink();
  const sink: FileSink = {
    write: (f: OutFile) => files.write(f),
    read: (p) => files.read(p === path ? other : p),
  };
  const input = fixtureCorpus();
  const b = new IndexBuilder(input.meta, OPTS, sink, new MemorySpill());
  for (const d of input.docs) b.add(d);
  try {
    b.finish(input);
  } catch (e) {
    if (e instanceof GateError) return e.failures;
    throw e;
  }
  return [];
}

describe("CheckedSink", () => {
  const text = (path: string, n = 3): OutFile => ({ path, bytes: new Uint8Array(n) });

  it("counts and hashes what it passes on", () => {
    const inner = new MemorySink();
    const s = new CheckedSink(inner);
    s.write(text("idx/v1/b/y.json", 5));
    s.write(text("idx/v1/a/x.json"));
    expect(s.gate(1)).toEqual([]);
    expect([s.count, s.bytes, s.bytesByDir]).toEqual([2, 8, { a: 3, b: 5 }]);
    expect(s.largest).toEqual({ path: "idx/v1/b/y.json", bytes: 5 });
    expect(s.sha256Tree).toBe(sha256Tree(inner.files));
  });

  it("reports duplicates, oversized files, broken binaries and too many files together", () => {
    const s = new CheckedSink(new MemorySink());
    s.write(text("a.json"));
    s.write(text("a.json"));
    s.write(text("big.json", MAX_FILE_BYTES + 1));
    s.write(text("broken.bin", 64));
    const fail = s.gate(19_000);
    expect(fail).toHaveLength(4);
    expect(fail[0]).toMatch(/duplicate path a.json/);
    expect(fail[1]).toMatch(/20 MiB/);
    expect(fail[2]).toMatch(/^broken.bin/);
    expect(fail[3]).toMatch(/files > 19000/);
  });
});

describe("read-back gates", () => {
  it("pass on a correct build", () => {
    expect(buildSwapping("none", "none")).toEqual([]);
  });

  it("notice doc records that do not decode to their source rows", () => {
    const fail = buildSwapping(paths.doc(3, 1), paths.doc(3, 0));
    expect(fail).toHaveLength(5); // capped
    expect(fail[0]).toBe("doc 512 does not decode to its source row");
  });

  it("notice title terms that do not lead back to their paper", () => {
    const fail = buildSwapping(paths.pack(3, 0), paths.pack(3, 1));
    expect(fail.length).toBeGreaterThan(0);
    expect(fail[0]).toMatch(/title term ".+" of doc \d+ is not indexed/);
  });
});

describe("IndexBuilder", () => {
  it("rejects documents out of order and a count that differs from meta", () => {
    const input = fixtureCorpus();
    const b = new IndexBuilder(input.meta, OPTS, new MemorySink(), new MemorySpill());
    const [first, second] = input.docs;
    if (first === undefined || second === undefined) throw new Error("fixture");
    expect(() => b.add(second)).toThrow(/out of order/);
    b.add(first);
    expect(() => b.finish(input)).toThrow(/1 documents, meta.n_docs 600/);
  });
});
