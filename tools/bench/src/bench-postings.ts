/**
 * Postings compression on the real index (doc 08 §6): BP128 as served, against varint gaps
 * and plain u32 ids. Every posting list of evenly spaced lexicon packs is decoded and its
 * segments are encoded again each way; impacts, counts and title bits are the same for all
 * three and are left out.
 *
 *   tsx src/bench-postings.ts [--site out/full/site] [--packs 60] [--rounds 7]
 *
 * Decode time is the median of `rounds` passes in Node (the V8 engine that Workers also run).
 */
import { mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { parseArgs } from "node:util";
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
import { decodePostingList, NO_TAIL, PackReader, TailFileReader } from "@rpde/index-format";

const REPO = resolve(import.meta.dirname, "../../..");
const CLASSES = [
  { name: "1-7", max: 7 },
  { name: "8-127", max: 127 },
  { name: "128-1023", max: 1023 },
  { name: "1024+", max: Number.POSITIVE_INFINITY },
] as const;

interface Encoded {
  readonly postings: number;
  readonly counts: Uint32Array;
  readonly bp128: Uint8Array;
  readonly varint: Uint8Array;
  /** Sum of all decoded ids: every codec must reproduce it. */
  readonly checksum: number;
}

/** Encodes all segments of one length class back to back with each codec. */
function encode(segments: readonly Uint32Array[]): Encoded {
  const bp = new ByteWriter();
  const vi = new ByteWriter();
  let postings = 0;
  let checksum = 0;
  for (const ids of segments) {
    postings += ids.length;
    for (const id of ids) checksum += id;
    const gaps = deltaEncode(ids.slice());
    encodeBP128(gaps, bp);
    for (const g of gaps) writeVarint(vi, g);
  }
  return {
    postings,
    counts: Uint32Array.from(segments, (s) => s.length),
    bp128: bp.finish().slice(),
    varint: vi.finish().slice(),
    checksum,
  };
}

type Decode = (e: Encoded, out: Uint32Array) => number;

const decoders: Record<"bp128" | "varint", Decode> = {
  bp128(e, out) {
    let at = 0;
    let sum = 0;
    for (const n of e.counts) {
      at = decodeBP128(e.bp128, at, n, out);
      prefixSum(out, 0, n);
      sum += (out[n - 1] as number) & 1; // keeps the work from being optimised away
    }
    return sum;
  },
  varint(e, out) {
    const r = new ByteReader(e.varint);
    let sum = 0;
    for (const n of e.counts) {
      for (let i = 0; i < n; i++) out[i] = readVarint(r);
      prefixSum(out, 0, n);
      sum += (out[n - 1] as number) & 1;
    }
    return sum;
  },
};

function verify(e: Encoded, out: Uint32Array): void {
  let bp = 0;
  let vi = 0;
  let at = 0;
  const r = new ByteReader(e.varint);
  for (const n of e.counts) {
    at = decodeBP128(e.bp128, at, n, out);
    prefixSum(out, 0, n);
    for (let i = 0; i < n; i++) bp += out[i] as number;
    for (let i = 0; i < n; i++) out[i] = readVarint(r);
    prefixSum(out, 0, n);
    for (let i = 0; i < n; i++) vi += out[i] as number;
  }
  if (bp !== e.checksum || vi !== e.checksum) throw new Error("a codec did not round-trip");
}

const median = (xs: number[]) => xs.sort((a, b) => a - b)[xs.length >> 1] as number;

function time(run: () => number, rounds: number, postings: number): number {
  const ms: number[] = [];
  let sink = 0;
  for (let i = 0; i < rounds + 2; i++) {
    const t0 = performance.now();
    sink += run();
    if (i >= 2) ms.push(performance.now() - t0); // the first two passes warm the JIT
  }
  if (Number.isNaN(sink)) throw new Error("unreachable");
  return (median(ms) * 1e6) / postings;
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      site: { type: "string", default: "out/full/site" },
      packs: { type: "string", default: "60" },
      rounds: { type: "string", default: "7" },
    },
  });
  const site = resolve(REPO, values.site);
  const { index_version } = JSON.parse(await readFile(join(site, "idx/manifest.json"), "utf8")) as {
    index_version: number;
  };
  const dir = join(site, "idx", `v${index_version}`, "lex");
  const packs = (await readdir(dir)).filter((f) => /^h\d+\.bin$/.test(f)).sort();
  const wanted = Math.min(Number(values.packs), packs.length);
  const classes: Uint32Array[][] = CLASSES.map(() => []);
  const tails = new Map<string, TailFileReader>();
  let lists = 0;
  const collect = (list: Uint8Array) => {
    lists++;
    for (const s of decodePostingList(list)) {
      const ids = Uint32Array.from(s.docIds);
      classes[CLASSES.findIndex((c) => ids.length <= c.max)]?.push(ids);
    }
  };
  for (let i = 0; i < wanted; i++) {
    const file = packs[Math.floor((i * packs.length) / wanted)] as string;
    const pack = new PackReader(await readFile(join(dir, file)));
    for (let t = 0; t < pack.nTerms; t++) {
      const e = pack.entry(t);
      collect(pack.head(e));
      if (e.tailFile !== NO_TAIL) {
        const name = `t${String(e.tailFile).padStart(4, "0")}.bin`;
        let tail = tails.get(name);
        if (tail === undefined) {
          tail = new TailFileReader(await readFile(join(dir, name)));
          tails.set(name, tail);
        }
        collect(tail.list(e.tailOff, e.tailLen));
      }
    }
  }

  const longest = classes.flat().reduce((m, s) => Math.max(m, s.length), 0);
  const out = new Uint32Array(longest);
  const rows = [
    ...CLASSES.map((c, i) => [c.name, classes[i] ?? []] as const),
    ["all", classes.flat()] as const,
  ]
    .filter(([, segments]) => segments.length > 0)
    .map(([name, segments]) => {
      const e = encode(segments);
      verify(e, out);
      return {
        segment_length: name,
        segments: segments.length,
        postings: e.postings,
        bits: {
          plain: 32,
          varint: (8 * e.varint.length) / e.postings,
          bp128: (8 * e.bp128.length) / e.postings,
        },
        decode_ns: {
          varint: time(() => decoders.varint(e, out), Number(values.rounds), e.postings),
          bp128: time(() => decoders.bp128(e, out), Number(values.rounds), e.postings),
        },
      };
    });
  const result = {
    when: new Date().toISOString(),
    index_version,
    packs_sampled: wanted,
    packs_total: packs.length,
    posting_lists: lists,
    node: process.version,
    rows,
  };
  await mkdir(join(REPO, "docs/results"), { recursive: true });
  await writeFile(
    join(REPO, "docs/results/postings-compression.json"),
    `${JSON.stringify(result, null, 1)}\n`,
  );
  for (const r of rows) {
    console.log(
      `${r.segment_length.padEnd(9)} ${String(r.postings).padStart(9)} postings  ` +
        `bits varint ${r.bits.varint.toFixed(2)} bp128 ${r.bits.bp128.toFixed(2)}  ` +
        `ns varint ${r.decode_ns.varint.toFixed(2)} bp128 ${r.decode_ns.bp128.toFixed(2)}`,
    );
  }
}

await main();
