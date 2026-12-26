import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  CardBlockReader,
  ClusterReader,
  CoreFeatures,
  DocBlockReader,
  decodePostingList,
  FormatError,
  GraphBlockReader,
  IdMapReader,
  ImpactFeatures,
  PackReader,
  type ReadOptions,
  readCentroids,
  readModel,
  readSuggest,
  TailFileReader,
} from "../src/index.js";
import { sampleFiles } from "./samples.js";

/** Fully decode a file of the given sample kind, touching every record. */
const decoders: Record<string, (b: Uint8Array, o: ReadOptions) => unknown> = {
  card: (b, o) => {
    const r = new CardBlockReader(b, o);
    for (let i = 0; i < r.count; i++) r.card(i);
  },
  doc: (b, o) => {
    const r = new DocBlockReader(b, o);
    for (let i = 0; i < r.count; i++) r.doc(i);
  },
  featureCore: (b, o) => {
    const r = new CoreFeatures(b, [], o);
    for (let i = 0; i < r.count; i++) r.citesLog(i);
  },
  featureImpact: (b, o) => {
    const r = new ImpactFeatures(b, o);
    for (let i = 0; i < r.count; i++) r.citerankP(i);
  },
  pack: (b, o) => {
    const r = new PackReader(b, o);
    for (let i = 0; i < r.nTerms; i++) decodePostingList(r.head(r.entry(i)));
  },
  tail: (b, o) => new TailFileReader(b, o),
  centroids: (b, o) => readCentroids(b, o),
  cluster: (b, o) => {
    const r = new ClusterReader(b, o);
    for (let i = 0; i < r.n; i++) r.codeBytes(i);
  },
  graph: (b, o) => {
    const r = new GraphBlockReader(b, o);
    for (let i = 0; i < r.count; i++) {
      r.out(i);
      r.in(i);
      r.sim(i);
    }
  },
  idmap: (b, o) => new IdMapReader(b, o).lookup(1n),
  model: (b, o) => readModel(b, o),
  suggest: (b, o) => readSuggest(b, o),
};

/** Run a decode; only success or FormatError are acceptable outcomes. */
function outcome(fn: () => unknown): "ok" | "rejected" {
  try {
    fn();
    return "ok";
  } catch (e) {
    if (e instanceof FormatError) return "rejected";
    throw e;
  }
}

const files = sampleFiles();

describe("fuzz: corrupt files never crash a reader", () => {
  for (const [name, file] of Object.entries(files)) {
    const decode = decoders[name];
    if (decode === undefined) throw new Error(`no decoder for ${name}`);

    it(`${name}: the pristine file decodes with checksum verification`, () => {
      expect(outcome(() => decode(file, { verify: true }))).toBe("ok");
    });

    it(`${name}: any single bit flip is rejected when verifying`, () => {
      for (let bit = 0; bit < file.length * 8; bit++) {
        const b = file.slice();
        b[bit >> 3] = (b[bit >> 3] as number) ^ (1 << (bit & 7));
        expect(
          outcome(() => decode(b, { verify: true })),
          `bit ${bit}`,
        ).toBe("rejected");
      }
    });

    it(`${name}: random corruption without verification throws only FormatError`, () => {
      fc.assert(
        fc.property(
          fc.array(fc.tuple(fc.nat(file.length - 1), fc.integer({ min: 1, max: 255 })), {
            minLength: 1,
            maxLength: 8,
          }),
          (flips) => {
            const b = file.slice();
            for (const [at, x] of flips) b[at] = (b[at] as number) ^ x;
            outcome(() => decode(b, { verify: false }));
          },
        ),
        { numRuns: 300 },
      );
    });

    it(`${name}: every truncation is rejected`, () => {
      for (let len = 0; len < file.length; len++) {
        expect(
          outcome(() => decode(file.subarray(0, len), { verify: false })),
          `len ${len}`,
        ).toBe("rejected");
      }
    });
  }

  it("random bytes are rejected", () => {
    fc.assert(
      fc.property(fc.uint8Array({ maxLength: 400 }), (bytes) => {
        for (const decode of Object.values(decoders)) {
          expect(outcome(() => decode(bytes, { verify: false }))).toBe("rejected");
        }
      }),
      { numRuns: 300 },
    );
  });
});
