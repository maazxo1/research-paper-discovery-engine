import { Kind } from "./constants.js";
import { check } from "./errors.js";
import { openFile, type ReadOptions, writeFile } from "./header.js";

/** Feature flags (doc 04 §6). */
export const FeatureFlag = {
  openAccess: 1,
  retracted: 2,
  hasAbstract: 4,
  preprint: 8,
  surveyTitle: 16,
} as const;

/** What filters, sorts and the ranker know about a document, quantised by the pipeline (§6). */
export interface Features {
  /** Publication year; 0 = unknown. Stored as year − 1900 in one byte (1901–2155). */
  readonly year: number;
  /** Follows from `subfield`: the manifest holds each subfield's field. */
  readonly field: number;
  readonly subfield: number;
  readonly flags: number;
  readonly citesLog: number;
  readonly velocity: number;
  readonly citerankP: number;
}

const u8 = (v: number, name: string): number => {
  if (!Number.isInteger(v) || v < 0 || v > 255) throw new RangeError(`feature ${name}: ${v}`);
  return v;
};

const yearByte = (y: number): number => {
  if (y !== 0 && (y <= 1900 || y > 2155)) throw new RangeError(`year ${y}`);
  return y === 0 ? 0 : y - 1900;
};

const CORE_COLUMNS = 4;
const IMPACT_COLUMNS = 2;

/**
 * Collects every document's features and writes the two files. One byte per document and
 * column, whole columns one after another, stored raw: inflating them in JavaScript would
 * cost more Worker CPU than receiving the extra bytes (doc 04 §3).
 */
export class FeatureWriter {
  private readonly core: Uint8Array;
  private readonly impact: Uint8Array;
  private readonly fieldOf: number[] = [];

  constructor(private readonly n: number) {
    this.core = new Uint8Array(n * CORE_COLUMNS);
    this.impact = new Uint8Array(n * IMPACT_COLUMNS);
  }

  set(doc: number, f: Features): void {
    const { n, core, impact } = this;
    if (!Number.isInteger(doc) || doc < 0 || doc >= n) throw new RangeError(`document ${doc}`);
    const s = u8(f.subfield, "subfield");
    const known = this.fieldOf[s];
    if (known !== undefined && known !== f.field) {
      throw new RangeError(`subfield ${s} is in field ${known} and in field ${f.field}`);
    }
    this.fieldOf[s] = u8(f.field, "field");
    core[doc] = yearByte(f.year);
    core[n + doc] = u8(f.flags, "flags");
    core[2 * n + doc] = s;
    core[3 * n + doc] = u8(f.citesLog, "citesLog");
    impact[doc] = u8(f.velocity, "velocity");
    impact[n + doc] = u8(f.citerankP, "citerankP");
  }

  /** `count` subfields; one no document has gets field 0. */
  subfieldFields(count: number): number[] {
    if (this.fieldOf.length > count) throw new RangeError(`more than ${count} subfields`);
    return Array.from({ length: count }, (_, s) => this.fieldOf[s] ?? 0);
  }

  writeCore(): Uint8Array {
    return writeFile(Kind.featureCore, this.n, this.core);
  }

  writeImpact(): Uint8Array {
    return writeFile(Kind.featureImpact, this.n, this.impact);
  }
}

function open(file: Uint8Array, kind: Kind, columns: number, opts: ReadOptions) {
  const { header, payload } = openFile(file, kind, opts);
  check(payload.length === header.itemCount * columns, "features: size does not match the count");
  return { n: header.itemCount, b: payload };
}

/**
 * `feat/core.bin`: year, flags, subfield and citations of every document. The Worker loads
 * all of it or none: filters and ranking must not depend on which documents happen to be in
 * memory. Hot path: plain byte reads, no objects per document.
 */
export class CoreFeatures {
  readonly count: number;
  private readonly b: Uint8Array;

  /** `subfieldFields` is the manifest's `features.subfield_fields`. */
  constructor(
    file: Uint8Array,
    private readonly subfieldFields: readonly number[],
    opts: ReadOptions = {},
  ) {
    const { n, b } = open(file, Kind.featureCore, CORE_COLUMNS, opts);
    this.count = n;
    this.b = b;
  }

  private at(doc: number, column: number): number {
    if (!(doc >= 0 && doc < this.count)) throw new RangeError(`no features for document ${doc}`);
    return this.b[column * this.count + doc] as number;
  }

  /** 0 when unknown. */
  year(doc: number): number {
    const y = this.at(doc, 0);
    return y === 0 ? 0 : 1900 + y;
  }
  flags(doc: number): number {
    return this.at(doc, 1);
  }
  subfield(doc: number): number {
    return this.at(doc, 2);
  }
  field(doc: number): number {
    return this.subfieldFields[this.at(doc, 2)] ?? 0;
  }
  citesLog(doc: number): number {
    return this.at(doc, 3);
  }
}

/** `feat/impact.bin`: only the "influential now" and "seminal" orders read it. */
export class ImpactFeatures {
  readonly count: number;
  private readonly b: Uint8Array;

  constructor(file: Uint8Array, opts: ReadOptions = {}) {
    const { n, b } = open(file, Kind.featureImpact, IMPACT_COLUMNS, opts);
    this.count = n;
    this.b = b;
  }

  velocity(doc: number): number {
    return this.b[doc] ?? 0;
  }
  citerankP(doc: number): number {
    return this.b[this.count + doc] ?? 0;
  }
}

/** `cites_log` / `velocity` quantisation: round(16 · log2(1 + n)), capped at 255 (§6). */
export function quantizeLogCount(n: number): number {
  return Math.min(255, Math.round(16 * Math.log2(1 + Math.max(0, n))));
}
