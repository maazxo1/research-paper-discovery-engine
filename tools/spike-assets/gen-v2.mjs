// Spike 02b: dummy index in the ADR-025 (format v2) layout, enough files to measure the
// per-search read pattern and the hot-set load. Random bytes, so nothing compresses.
import { randomBytes } from "node:crypto";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

const root = join(import.meta.dirname, "public");
const KB = 1024;
const pad = (n, w) => String(n).padStart(w, "0");
const layout = [
  // per-search reads
  ["pack", 600, 64 * KB, (i) => `lex/h${pad(i, 5)}.bin`], // hashed postings packs (term dir + heads)
  ["tail", 100, 128 * KB, (i) => `lex/t${pad(i, 4)}.bin`], // long-list tails
  ["cluster", 600, 62 * KB, (i) => `vec/k${pad(i, 4)}.bin`], // 244 × (128 B code + 128 B int8)
  // hot set, loaded once per isolate
  ["proj", 1, 512 * KB, () => "vec/proj.bin"],
  ["centroids", 1, 1024 * KB, () => "vec/centroids.bin"],
  ["ltr", 1, 600 * KB, () => "model/ltr.bin"],
  ["feat", 16, 512 * KB, (i) => `feat/f${pad(i, 2)}.bin`], // 8 B/doc × 65,536 docs
];
rmSync(root, { recursive: true, force: true });
const files = [];
let total = 0;
for (const [cat, count, size, path] of layout) {
  for (let i = 0; i < count; i++) {
    const rel = `idx/v2/${path(i)}`;
    mkdirSync(dirname(join(root, rel)), { recursive: true });
    writeFileSync(join(root, rel), randomBytes(size));
    files.push([cat, `/${rel}`, size]);
    total += size;
  }
}
writeFileSync(join(root, "idx/manifest.json"), JSON.stringify({ files }));
console.log(`files: ${files.length + 1}, bytes: ${(total / 2 ** 20).toFixed(0)} MiB`);
