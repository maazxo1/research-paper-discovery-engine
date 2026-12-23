// Phase-1 step 1.0: per-record raw inflate, native DecompressionStream vs fflate (25 card-sized records).
import { deflateRawSync } from "node:zlib";
import { inflateSync } from "fflate";

const words =
  "graph neural network retrieval dense sparse ranking citation transformer protein language model".split(
    " ",
  );
let seed = 7;
const rnd = (): number => {
  seed = (seed * 1103515245 + 12345) % 2147483648;
  return seed / 2147483648;
};
const text = () =>
  Array.from({ length: 70 }, () => words[Math.floor(rnd() * words.length)]).join(" ");
const records = Array.from(
  { length: 25 },
  () => new Uint8Array(deflateRawSync(Buffer.from(text()))),
);

async function native(): Promise<number> {
  let n = 0;
  for (const r of records) {
    const s = new Blob([r]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
    n += (await new Response(s).arrayBuffer()).byteLength;
  }
  return n;
}
function js(): number {
  let n = 0;
  for (const r of records) n += inflateSync(r).byteLength;
  return n;
}
const time = async (f: () => unknown, iters = 400) => {
  for (let i = 0; i < 50; i++) await f();
  const t = performance.now();
  for (let i = 0; i < iters; i++) await f();
  return ((performance.now() - t) / iters).toFixed(3);
};
console.log(`25 records (${records.reduce((a, r) => a + r.byteLength, 0)} B compressed)`);
console.log("native DecompressionStream ms/batch:", await time(native));
console.log("fflate inflateSync         ms/batch:", await time(js));
const raw = records.map((r) => inflateSync(r).byteLength);
const outs = raw.map((n) => new Uint8Array(n));
function jsSized(): number {
  let n = 0;
  for (let i = 0; i < records.length; i++)
    n += inflateSync(records[i] as Uint8Array, { out: outs[i] as Uint8Array }).byteLength;
  return n;
}
const { inflateRawSync } = await import("node:zlib");
function nodeZlib(): number {
  let n = 0;
  for (const r of records) n += inflateRawSync(r).byteLength;
  return n;
}
console.log("fflate, pre-sized output  ms/batch:", await time(jsSized, 2000));
console.log("node zlib (reference)     ms/batch:", await time(nodeZlib, 2000));
console.log("fflate again (warm)       ms/batch:", await time(js, 2000));
