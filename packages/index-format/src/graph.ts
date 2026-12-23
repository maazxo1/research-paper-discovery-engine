import {
  ByteReader,
  ByteWriter,
  decodeBP128,
  deltaEncode,
  encodeBP128,
  prefixSum,
  readVarint,
  writeVarint,
} from "@rpde/codecs";
import { BLOCK_DOCS, Kind } from "./constants.js";
import { check, guard } from "./errors.js";
import { openFile, type ReadOptions, writeFile } from "./header.js";

/**
 * Graph blocks `graph/g{blk}.bin` (kind 10, doc 04 §9): the in-corpus citation graph and
 * similarity edges of 512 consecutive doc ids. Payload: `u32 out_len, in_len, sim_len`, then
 * three sections, each `u32 off[n+1]` (byte offsets into the section's data) + data:
 *   OUT: per node `varint count`, BP128 delta-coded ascending doc ids (papers it cites)
 *   IN:  same (papers citing it), then `u8 score[count]` (citerank_p of each citing paper)
 *   SIM: per node `varint count`, then count × (u32 doc, u8 score, u8 components), best first
 */
export interface InEdge {
  readonly doc: number;
  readonly score: number;
}

export interface SimEdge {
  readonly doc: number;
  readonly score: number;
  /** cocite, coupling, emb_sim as 3 × 2-bit buckets (bits 0–5); bits 6–7 spare. */
  readonly components: number;
}

export interface GraphNode {
  readonly out: readonly number[];
  readonly in: readonly InEdge[];
  readonly sim: readonly SimEdge[];
}

const u8 = (v: number, what: string): number => {
  if (!Number.isInteger(v) || v < 0 || v > 255) throw new RangeError(`${what}: ${v}`);
  return v;
};

function ascending(ids: readonly number[], what: string): void {
  for (let i = 1; i < ids.length; i++) {
    if ((ids[i] as number) <= (ids[i - 1] as number))
      throw new RangeError(`${what}: not strictly ascending`);
  }
}

function section(n: number, encodeNode: (w: ByteWriter, i: number) => void): Uint8Array {
  const data = new ByteWriter();
  const offs: number[] = [0];
  for (let i = 0; i < n; i++) {
    encodeNode(data, i);
    offs.push(data.length);
  }
  const w = new ByteWriter(4 * (n + 1) + data.length);
  for (const o of offs) w.u32(o);
  w.bytes(data.finish());
  return w.finish().slice();
}

export function writeGraphBlock(nodes: readonly GraphNode[]): Uint8Array {
  if (nodes.length > BLOCK_DOCS) throw new RangeError(`at most ${BLOCK_DOCS} nodes per block`);
  const n = nodes.length;
  const out = section(n, (w, i) => {
    const ids = (nodes[i] as GraphNode).out;
    ascending(ids, "out edges");
    writeVarint(w, ids.length);
    encodeBP128(deltaEncode(Uint32Array.from(ids)), w);
  });
  const inn = section(n, (w, i) => {
    const edges = [...(nodes[i] as GraphNode).in].sort((a, b) => a.doc - b.doc);
    ascending(
      edges.map((e) => e.doc),
      "in edges",
    );
    writeVarint(w, edges.length);
    encodeBP128(deltaEncode(Uint32Array.from(edges, (e) => e.doc)), w);
    for (const e of edges) w.u8(u8(e.score, "in score"));
  });
  const sim = section(n, (w, i) => {
    const edges = (nodes[i] as GraphNode).sim;
    writeVarint(w, edges.length);
    for (const e of edges) {
      w.u32(e.doc);
      w.u8(u8(e.score, "sim score"));
      w.u8(u8(e.components, "sim components"));
    }
  });
  const w = new ByteWriter(12 + out.length + inn.length + sim.length);
  w.u32(out.length);
  w.u32(inn.length);
  w.u32(sim.length);
  w.bytes(out);
  w.bytes(inn);
  w.bytes(sim);
  return writeFile(Kind.graph, n, w.finish());
}

export class GraphBlockReader {
  readonly count: number;
  private readonly sections: [Uint8Array, Uint8Array, Uint8Array];

  constructor(file: Uint8Array, opts: ReadOptions = {}) {
    const { header, payload } = openFile(file, Kind.graph, opts);
    const n = header.itemCount;
    check(n <= BLOCK_DOCS, "graph block too large");
    this.count = n;
    this.sections = guard("graph block", () => {
      const r = new ByteReader(payload);
      const lens = [r.u32(), r.u32(), r.u32()];
      const [a = 0, b = 0, c = 0] = lens;
      check(12 + a + b + c === payload.length, "graph section sizes");
      let at = 12;
      const secs = lens.map((len) => {
        const s = payload.subarray(at, at + len);
        at += len;
        check(len >= 4 * (n + 1), "graph offset table runs past end");
        return s;
      });
      return secs as [Uint8Array, Uint8Array, Uint8Array];
    });
  }

  /** The data of node `i` in section `s` (bounds-checked). */
  private node(s: 0 | 1 | 2, i: number): ByteReader {
    check(Number.isInteger(i) && i >= 0 && i < this.count, `graph node ${i} out of range`);
    const sec = this.sections[s];
    const r = new ByteReader(sec, 4 * i);
    const start = r.u32();
    const end = r.u32();
    const base = 4 * (this.count + 1);
    check(start <= end && base + end <= sec.length, "graph node range");
    return new ByteReader(sec.subarray(base + start, base + end));
  }

  /** Papers that node `i` cites, ascending doc ids. */
  out(i: number): Uint32Array {
    return guard("graph out", () => {
      const r = this.node(0, i);
      const n = readVarint(r);
      check(n <= r.bytes.length * 8, "graph out count");
      const ids = new Uint32Array(n);
      const end = decodeBP128(r.bytes, r.pos, n, ids);
      check(end === r.bytes.length, "graph out trailing bytes");
      prefixSum(ids, 0, n);
      return ids;
    });
  }

  /** Papers citing node `i`, ascending, with each citing paper's citerank percentile. */
  in(i: number): { docs: Uint32Array; scores: Uint8Array } {
    return guard("graph in", () => {
      const r = this.node(1, i);
      const n = readVarint(r);
      check(n <= r.bytes.length * 8, "graph in count");
      const docs = new Uint32Array(n);
      const end = decodeBP128(r.bytes, r.pos, n, docs);
      check(end + n === r.bytes.length, "graph in size");
      prefixSum(docs, 0, n);
      return { docs, scores: r.bytes.subarray(end, end + n) };
    });
  }

  /** Similar papers of node `i`, best first. */
  sim(i: number): SimEdge[] {
    return guard("graph sim", () => {
      const r = this.node(2, i);
      const n = readVarint(r);
      check(r.pos + 6 * n === r.bytes.length, "graph sim size");
      const out: SimEdge[] = [];
      for (let k = 0; k < n; k++) out.push({ doc: r.u32(), score: r.u8(), components: r.u8() });
      return out;
    });
  }
}
