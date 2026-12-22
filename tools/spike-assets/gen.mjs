// Generates a dummy index with the v1 layout from docs/04 §2: same file counts and sizes.
// Random bytes, so nothing compresses and the upload is a worst case.
import { randomBytes } from "node:crypto";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

const root = join(import.meta.dirname, "public");
const KB = 1024;
const pad = (n, w) => String(n).padStart(w, "0");
// [category, count, bytes per file, path(i)]
const layout = [
  ["docs", 1954, 384 * KB, (i) => `docs/b${pad(i, 5)}.bin`],
  ["cols", 176, 80 * KB, (i) => `cols/c${pad(i % 11, 2)}/c${pad(i, 3)}.bin`],
  ["lexroot", 1, 15 * KB, () => "lex/root.bin"],
  ["dict", 730, 62 * KB, (i) => `lex/d${pad(i, 5)}.bin`],
  ["post", 3700, 96 * KB, (i) => `lex/p${pad(i, 5)}.bin`],
  ["long", 40, 1792 * KB, (i) => `lex/l${pad(i, 3)}.bin`],
  ["proj", 1, 1024 * KB, () => "vec/proj.bin"],
  ["centroids", 1, 2048 * KB, () => "vec/centroids.bin"],
  ["cluster", 4096, 100 * KB, (i) => `vec/k${pad(i, 4)}.bin`],
  ["graph", 1954, 104 * KB, (i) => `graph/g${pad(i, 5)}.bin`],
  ["idmap", 256, 160 * KB, (i) => `idmap/${i.toString(16).padStart(2, "0")}.bin`],
  ["suggest", 1000, 20 * KB, (i) => `suggest/s${pad(i, 4)}.bin`],
  ["author", 1500, 40 * KB, (i) => `ent/a${pad(i, 4)}.bin`],
  ["topic", 20, 100 * KB, (i) => `ent/t${pad(i, 2)}.bin`],
  ["ltr", 1, 600 * KB, () => "model/ltr.bin"],
];
const extra = Number(process.argv[2] ?? 0); // optional padding files to probe the count cap

rmSync(root, { recursive: true, force: true });
const files = [];
let total = 0;
for (const [cat, count, size, path] of layout) {
  for (let i = 0; i < count; i++) {
    const rel = `idx/v1/${path(i)}`;
    const full = join(root, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, randomBytes(size));
    files.push([cat, `/${rel}`, size]);
    total += size;
  }
}
for (let i = 0; i < extra; i++) {
  const rel = `idx/pad/x${pad(i, 5)}.bin`;
  mkdirSync(dirname(join(root, rel)), { recursive: true });
  writeFileSync(join(root, rel), randomBytes(1024));
  total += 1024;
}
writeFileSync(join(root, "idx/manifest.json"), JSON.stringify({ files }));
console.log(`files: ${files.length + extra + 1}, bytes: ${(total / 2 ** 30).toFixed(2)} GiB`);
