import { FEATURE_CHUNK_DOCS, FEATURE_RECORD_BYTES, Kind } from "./constants.js";
import { check } from "./errors.js";
import { openFile, type ReadOptions, writeFile } from "./header.js";

/** Feature flags, byte 4 of a record (doc 04 §6). */
export const FeatureFlag = {
  openAccess: 1,
  retracted: 2,
  hasAbstract: 4,
  preprint: 8,
  surveyTitle: 16,
} as const;

/** One 12-byte feature record (§6). All fields are already quantised by the pipeline. */
export interface Features {
  /** Publication year; 0 = unknown. Stored as year − 1900 in one byte (1901–2155). */
  readonly year: number;
  readonly field: number;
  readonly subfield: number;
  readonly flags: number;
  readonly citesLog: number;
  readonly velocity: number;
  readonly citerankP: number;
  readonly pagerankP: number;
  readonly citePctlAge: number;
  readonly venuePrior: number;
}

const u8 = (v: number, name: string): number => {
  if (!Number.isInteger(v) || v < 0 || v > 255) throw new RangeError(`feature ${name}: ${v}`);
  return v;
};

/** Build `feat/f{chunk}.bin`: records for consecutive doc ids starting at chunk × 32,768. */
export function writeFeatureChunk(records: readonly Features[]): Uint8Array {
  if (records.length > FEATURE_CHUNK_DOCS) throw new RangeError("too many records for a chunk");
  const out = new Uint8Array(records.length * FEATURE_RECORD_BYTES);
  records.forEach((f, i) => {
    const o = i * FEATURE_RECORD_BYTES;
    if (f.year !== 0 && (f.year <= 1900 || f.year > 2155)) throw new RangeError(`year ${f.year}`);
    if (!Number.isInteger(f.subfield) || f.subfield < 0 || f.subfield > 0xffff) {
      throw new RangeError(`subfield ${f.subfield}`);
    }
    out[o] = f.year === 0 ? 0 : f.year - 1900;
    out[o + 1] = u8(f.field, "field");
    out[o + 2] = f.subfield & 0xff;
    out[o + 3] = f.subfield >>> 8;
    out[o + 4] = u8(f.flags, "flags");
    out[o + 5] = u8(f.citesLog, "citesLog");
    out[o + 6] = u8(f.velocity, "velocity");
    out[o + 7] = u8(f.citerankP, "citerankP");
    out[o + 8] = u8(f.pagerankP, "pagerankP");
    out[o + 9] = u8(f.citePctlAge, "citePctlAge");
    out[o + 10] = u8(f.venuePrior, "venuePrior");
    out[o + 11] = 0;
  });
  // Stored raw: inflating 384 KiB in JavaScript costs more Worker CPU than receiving the extra
  // bytes (Phase 2 exit profile, doc 04 §3).
  return writeFile(Kind.feature, records.length, out);
}

/**
 * Zero-copy accessors over one chunk. Index `i` is the position in the chunk
 * (`doc_id & 32767`). Hot path: plain byte reads, no objects per document.
 */
export class FeatureChunk {
  readonly count: number;
  private readonly b: Uint8Array;

  constructor(file: Uint8Array, opts: ReadOptions = {}) {
    const { header, payload } = openFile(file, Kind.feature, opts);
    check(header.itemCount <= FEATURE_CHUNK_DOCS, "feature chunk too large");
    check(payload.length === header.itemCount * FEATURE_RECORD_BYTES, "feature payload size");
    this.count = header.itemCount;
    this.b = payload;
  }

  private at(i: number, k: number): number {
    return this.b[i * FEATURE_RECORD_BYTES + k] ?? 0;
  }

  /** 0 when unknown. */
  year(i: number): number {
    const y = this.at(i, 0);
    return y === 0 ? 0 : 1900 + y;
  }
  field(i: number): number {
    return this.at(i, 1);
  }
  subfield(i: number): number {
    return this.at(i, 2) | (this.at(i, 3) << 8);
  }
  flags(i: number): number {
    return this.at(i, 4);
  }
  citesLog(i: number): number {
    return this.at(i, 5);
  }
  velocity(i: number): number {
    return this.at(i, 6);
  }
  citerankP(i: number): number {
    return this.at(i, 7);
  }
  pagerankP(i: number): number {
    return this.at(i, 8);
  }
  citePctlAge(i: number): number {
    return this.at(i, 9);
  }
  venuePrior(i: number): number {
    return this.at(i, 10);
  }

  /** Materialise one record (tests, tooling; not for hot loops). */
  get(i: number): Features {
    check(Number.isInteger(i) && i >= 0 && i < this.count, `feature ${i} out of range`);
    return {
      year: this.year(i),
      field: this.field(i),
      subfield: this.subfield(i),
      flags: this.flags(i),
      citesLog: this.citesLog(i),
      velocity: this.velocity(i),
      citerankP: this.citerankP(i),
      pagerankP: this.pagerankP(i),
      citePctlAge: this.citePctlAge(i),
      venuePrior: this.venuePrior(i),
    };
  }
}

/** `cites_log` / `velocity` quantisation: round(16 · log2(1 + n)), capped at 255 (§6). */
export function quantizeLogCount(n: number): number {
  return Math.min(255, Math.round(16 * Math.log2(1 + Math.max(0, n))));
}
