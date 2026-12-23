/**
 * xxHash32 and xxHash64 (Yann Collet's XXH32 / XXH64, spec: github.com/Cyan4973/xxHash
 * doc/xxhash_spec.md). Pure TypeScript so the builder, the Worker and the browser hash
 * identically with no WASM to load. Verified against the official sanity vectors
 * (test/fixtures/xxhash-vectors.json, 1,410 cases per function).
 *
 * xxh64 uses BigInt: the Worker hashes at most 12 query terms per search, and the builder
 * hashes each distinct term once, so clarity wins over a 32-bit-limb implementation.
 */

const P32_1 = 0x9e3779b1;
const P32_2 = 0x85ebca77;
const P32_3 = 0xc2b2ae3d;
const P32_4 = 0x27d4eb2f;
const P32_5 = 0x165667b1;

function rotl32(x: number, r: number): number {
  return (x << r) | (x >>> (32 - r));
}

function u32le(b: Uint8Array, i: number): number {
  return (
    ((b[i] as number) |
      ((b[i + 1] as number) << 8) |
      ((b[i + 2] as number) << 16) |
      ((b[i + 3] as number) << 24)) >>>
    0
  );
}

function round32(acc: number, lane: number): number {
  return Math.imul(rotl32((acc + Math.imul(lane, P32_2)) | 0, 13), P32_1);
}

/** XXH32 of `data` with a 32-bit seed. Returns an unsigned 32-bit integer. */
export function xxh32(data: Uint8Array, seed = 0): number {
  const len = data.length;
  let i = 0;
  let h: number;
  if (len >= 16) {
    let v1 = (seed + P32_1 + P32_2) | 0;
    let v2 = (seed + P32_2) | 0;
    let v3 = seed | 0;
    let v4 = (seed - P32_1) | 0;
    for (; i + 16 <= len; i += 16) {
      v1 = round32(v1, u32le(data, i));
      v2 = round32(v2, u32le(data, i + 4));
      v3 = round32(v3, u32le(data, i + 8));
      v4 = round32(v4, u32le(data, i + 12));
    }
    h = (rotl32(v1, 1) + rotl32(v2, 7) + rotl32(v3, 12) + rotl32(v4, 18)) | 0;
  } else {
    h = (seed + P32_5) | 0;
  }
  h = (h + len) | 0;
  for (; i + 4 <= len; i += 4) {
    h = Math.imul(rotl32((h + Math.imul(u32le(data, i), P32_3)) | 0, 17), P32_4);
  }
  for (; i < len; i++) {
    h = Math.imul(rotl32((h + Math.imul(data[i] as number, P32_5)) | 0, 11), P32_1);
  }
  h ^= h >>> 15;
  h = Math.imul(h, P32_2);
  h ^= h >>> 13;
  h = Math.imul(h, P32_3);
  h ^= h >>> 16;
  return h >>> 0;
}

const M64 = 0xffffffffffffffffn;
const P64_1 = 0x9e3779b185ebca87n;
const P64_2 = 0xc2b2ae3d27d4eb4fn;
const P64_3 = 0x165667b19e3779f9n;
const P64_4 = 0x85ebca77c2b2ae63n;
const P64_5 = 0x27d4eb2f165667c5n;

function rotl64(x: bigint, r: bigint): bigint {
  return ((x << r) | (x >> (64n - r))) & M64;
}

function u64le(b: Uint8Array, i: number): bigint {
  return BigInt(u32le(b, i)) | (BigInt(u32le(b, i + 4)) << 32n);
}

function round64(acc: bigint, lane: bigint): bigint {
  return (rotl64((acc + lane * P64_2) & M64, 31n) * P64_1) & M64;
}

function mergeRound64(acc: bigint, val: bigint): bigint {
  return ((((acc ^ round64(0n, val)) * P64_1) & M64) + P64_4) & M64;
}

/** XXH64 of `data` with a 64-bit seed. Returns an unsigned 64-bit BigInt. */
export function xxh64(data: Uint8Array, seed = 0n): bigint {
  const len = data.length;
  const s = BigInt.asUintN(64, seed);
  let i = 0;
  let h: bigint;
  if (len >= 32) {
    let v1 = (s + P64_1 + P64_2) & M64;
    let v2 = (s + P64_2) & M64;
    let v3 = s;
    let v4 = (s - P64_1) & M64;
    for (; i + 32 <= len; i += 32) {
      v1 = round64(v1, u64le(data, i));
      v2 = round64(v2, u64le(data, i + 8));
      v3 = round64(v3, u64le(data, i + 16));
      v4 = round64(v4, u64le(data, i + 24));
    }
    h = (rotl64(v1, 1n) + rotl64(v2, 7n) + rotl64(v3, 12n) + rotl64(v4, 18n)) & M64;
    h = mergeRound64(h, v1);
    h = mergeRound64(h, v2);
    h = mergeRound64(h, v3);
    h = mergeRound64(h, v4);
  } else {
    h = (s + P64_5) & M64;
  }
  h = (h + BigInt(len)) & M64;
  for (; i + 8 <= len; i += 8) {
    h ^= round64(0n, u64le(data, i));
    h = (rotl64(h, 27n) * P64_1 + P64_4) & M64;
  }
  if (i + 4 <= len) {
    h ^= (BigInt(u32le(data, i)) * P64_1) & M64;
    h = (rotl64(h, 23n) * P64_2 + P64_3) & M64;
    i += 4;
  }
  for (; i < len; i++) {
    h ^= (BigInt(data[i] as number) * P64_5) & M64;
    h = (rotl64(h, 11n) * P64_1) & M64;
  }
  h ^= h >> 33n;
  h = (h * P64_2) & M64;
  h ^= h >> 29n;
  h = (h * P64_3) & M64;
  h ^= h >> 32n;
  return h;
}

/**
 * UTF-8 encoding without relying on host typings (this package targets plain ES2023).
 * Lone surrogates become U+FFFD, exactly as `TextEncoder` does.
 */
export function utf8Encode(str: string): Uint8Array {
  const out: number[] = [];
  for (let i = 0; i < str.length; i++) {
    let cp = str.charCodeAt(i);
    if (cp >= 0xd800 && cp <= 0xdbff) {
      const lo = str.charCodeAt(i + 1);
      if (lo >= 0xdc00 && lo <= 0xdfff) {
        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
        i++;
      } else {
        cp = 0xfffd;
      }
    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
      cp = 0xfffd;
    }
    if (cp < 0x80) out.push(cp);
    else if (cp < 0x800) out.push(0xc0 | (cp >> 6), 0x80 | (cp & 63));
    else if (cp < 0x10000) out.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 63), 0x80 | (cp & 63));
    else
      out.push(
        0xf0 | (cp >> 18),
        0x80 | ((cp >> 12) & 63),
        0x80 | ((cp >> 6) & 63),
        0x80 | (cp & 63),
      );
  }
  return Uint8Array.from(out);
}

/** XXH64 of a string's UTF-8 bytes, seed 0: the term hash of doc 04 §7.3. */
export function termHash(term: string): bigint {
  return xxh64(utf8Encode(term));
}

/** The pack a term lives in: `xxh64(term) mod n_packs` (doc 04 §7.3). */
export function termPack(term: string, nPacks: number): number {
  if (!Number.isInteger(nPacks) || nPacks <= 0) throw new RangeError(`bad nPacks ${nPacks}`);
  return Number(termHash(term) % BigInt(nPacks));
}
