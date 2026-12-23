/**
 * Snowball English ("Porter2") stemmer: a line-by-line port of the current official
 * algorithm, snowballstem/snowball `algorithms/english.sbl` (BSD-3-Clause, Martin Porter,
 * Richard Boulton, Olly Betts and others; licence text in ../LICENSE.snowball). It includes the post-2.0 revisions: the
 * `gener|commun|arsen|past|univers|later|emerg|organ|inter` R1 exceptions, `-ogist`,
 * the `inn|out|cann|herr|earr|even` -ing exceptions and the `aeo` double-consonant rule.
 *
 * Why a port and not the npm `porter2` package: that package implements an older revision
 * and disagrees with the official test vocabulary on 57 of 42,650 words (2026-12-23).
 * Correctness is proven by test/stem.test.ts, which requires a 100% match with
 * snowball-data `english/voc.txt` -> `output.txt`.
 *
 * Input contract: one lowercase word of `a-z` and `'` (the analyzer only stems such tokens).
 * The class mirrors the Snowball runtime: a cursor `c`, limits `l` / `lb`, and a slice
 * `bra..ket`. Comments quote the `.sbl` source being implemented.
 */

const VOWELS = "aeiouy";
const VOWELS_WXY = "aeiouywxY";
const VALID_LI = "cdeghkmnrt";
const AEO = "aeo";

/** `among` tables, as in english.sbl. Each list is searched for the longest match. */
const REGION_PREFIXES = [
  "gener",
  "commun",
  "arsen",
  "past",
  "univers",
  "later",
  "emerg",
  "organ",
  "inter",
] as const;

const EXCEPTIONS: ReadonlyMap<string, string> = new Map([
  ["skis", "ski"],
  ["skies", "sky"],
  ["idly", "idl"],
  ["gently", "gentl"],
  ["ugly", "ugli"],
  ["early", "earli"],
  ["only", "onli"],
  ["singly", "singl"],
  ["sky", "sky"],
  ["news", "news"],
  ["howe", "howe"],
  ["atlas", "atlas"],
  ["cosmos", "cosmos"],
  ["bias", "bias"],
  ["andes", "andes"],
]);

const STEP1A_APOS = ["'", "'s", "'s'"] as const;
const STEP1A = ["sses", "ied", "ies", "s", "us", "ss"] as const;
const STEP1B = ["eed", "eedly", "ed", "edly", "ingly", "ing", ""] as const;
const STEP1B_ING = ["y", "inn", "out", "cann", "herr", "earr", "even"] as const;
const STEP1B_EEDLY = ["proc", "exc", "succ"] as const;
const STEP1B_DOUBLE = [
  "at",
  "bl",
  "iz",
  "bb",
  "dd",
  "ff",
  "gg",
  "mm",
  "nn",
  "pp",
  "rr",
  "tt",
  "",
] as const;

const STEP2: ReadonlyMap<string, string | null> = new Map<string, string | null>([
  ["tional", "tion"],
  ["enci", "ence"],
  ["anci", "ance"],
  ["abli", "able"],
  ["entli", "ent"],
  ["izer", "ize"],
  ["ization", "ize"],
  ["ational", "ate"],
  ["ation", "ate"],
  ["ator", "ate"],
  ["alism", "al"],
  ["aliti", "al"],
  ["alli", "al"],
  ["fulness", "ful"],
  ["ousli", "ous"],
  ["ousness", "ous"],
  ["iveness", "ive"],
  ["iviti", "ive"],
  ["biliti", "ble"],
  ["bli", "ble"],
  ["ogist", "og"],
  ["ogi", null], // ('l' <-'og')
  ["fulli", "ful"],
  ["lessli", "less"],
  ["li", null], // (valid_LI delete)
]);
const STEP2_KEYS = [...STEP2.keys()];

const STEP3: ReadonlyMap<string, string | null> = new Map<string, string | null>([
  ["tional", "tion"],
  ["ational", "ate"],
  ["alize", "al"],
  ["icate", "ic"],
  ["iciti", "ic"],
  ["ical", "ic"],
  ["ful", ""],
  ["ness", ""],
  ["ative", null], // (R2 delete)
]);
const STEP3_KEYS = [...STEP3.keys()];

const STEP4 = [
  "al",
  "ance",
  "ence",
  "er",
  "ic",
  "able",
  "ible",
  "ant",
  "ement",
  "ment",
  "ent",
  "ism",
  "ate",
  "iti",
  "ous",
  "ive",
  "ize",
  "ion",
] as const;

const STEP5 = ["e", "l"] as const;

class SnowballEnglish {
  s: string;
  c = 0;
  l: number;
  lb = 0;
  bra = 0;
  ket = 0;
  p1: number;
  p2: number;
  yFound = false;

  constructor(word: string) {
    this.s = word;
    this.l = word.length;
    this.p1 = this.l;
    this.p2 = this.l;
  }

  // ---- runtime primitives -------------------------------------------------------------

  private ch(i: number): string {
    return this.s.charAt(i);
  }

  /** `<- str`: replace the slice bra..ket, adjusting limit and cursor like libstemmer. */
  sliceFrom(str: string): void {
    const adjustment = str.length - (this.ket - this.bra);
    this.s = this.s.slice(0, this.bra) + str + this.s.slice(this.ket);
    this.l += adjustment;
    if (this.c >= this.ket) this.c += adjustment;
    else if (this.c > this.bra) this.c = this.bra;
    this.ket = this.bra + str.length;
  }

  /** Grouping test going backward: the char before the cursor is (not) in `group`. */
  private inGroupingB(group: string): boolean {
    if (this.c <= this.lb || !group.includes(this.ch(this.c - 1))) return false;
    this.c--;
    return true;
  }

  private outGroupingB(group: string): boolean {
    if (this.c <= this.lb || group.includes(this.ch(this.c - 1))) return false;
    this.c--;
    return true;
  }

  /** `gopast v` / `gopast non-v`, forward mode. */
  private gopastInF(group: string): boolean {
    while (this.c < this.l) {
      const hit = group.includes(this.ch(this.c));
      this.c++;
      if (hit) return true;
    }
    return false;
  }

  private gopastOutF(group: string): boolean {
    while (this.c < this.l) {
      const hit = !group.includes(this.ch(this.c));
      this.c++;
      if (hit) return true;
    }
    return false;
  }

  /** `gopast v`, backward mode. */
  private gopastInB(group: string): boolean {
    while (this.c > this.lb) {
      const hit = group.includes(this.ch(this.c - 1));
      this.c--;
      if (hit) return true;
    }
    return false;
  }

  /** Literal string ending at the cursor (backward mode); moves the cursor before it. */
  private eqB(str: string): boolean {
    const start = this.c - str.length;
    if (start < this.lb || this.s.slice(start, this.c) !== str) return false;
    this.c = start;
    return true;
  }

  /** `substring` + `among`, backward mode: the longest entry ending at the cursor. */
  private amongB(entries: readonly string[]): string | null {
    let best: string | null = null;
    for (const e of entries) {
      if (best !== null && e.length <= best.length) continue;
      const start = this.c - e.length;
      if (start >= this.lb && this.s.slice(start, this.c) === e) best = e;
    }
    if (best !== null) this.c -= best.length;
    return best;
  }

  /** `among`, forward mode: the longest entry starting at the cursor. */
  private amongF(entries: readonly string[]): string | null {
    let best: string | null = null;
    for (const e of entries) {
      if (best !== null && e.length <= best.length) continue;
      if (this.c + e.length <= this.l && this.s.startsWith(e, this.c)) best = e;
    }
    if (best !== null) this.c += best.length;
    return best;
  }

  private get r1(): boolean {
    return this.p1 <= this.c;
  }

  private get r2(): boolean {
    return this.p2 <= this.c;
  }

  // ---- routines -----------------------------------------------------------------------

  /** prelude: drop a leading apostrophe; mark consonant-y as `Y`. */
  prelude(): void {
    // do ( ['{'}'] delete)
    if (this.s.startsWith("'")) {
      this.bra = 0;
      this.ket = 1;
      this.sliceFrom("");
    }
    // do ( ['y'] <-'Y' set Y_found)
    if (this.ch(0) === "y") {
      this.s = `Y${this.s.slice(1)}`;
      this.yFound = true;
    }
    // do repeat(goto (v ['y']) <-'Y' set Y_found): left to right, seeing earlier changes
    for (let i = 0; i + 1 < this.l; i++) {
      if (VOWELS.includes(this.ch(i)) && this.ch(i + 1) === "y") {
        this.s = `${this.s.slice(0, i + 1)}Y${this.s.slice(i + 2)}`;
        this.yFound = true;
      }
    }
    this.c = 0;
  }

  markRegions(): void {
    this.p1 = this.l;
    this.p2 = this.l;
    this.c = 0;
    // among(...) or (gopast v gopast non-v)
    if (this.amongF(REGION_PREFIXES) === null) {
      this.c = 0;
      if (!this.gopastInF(VOWELS) || !this.gopastOutF(VOWELS)) return;
    }
    this.p1 = this.c; // setmark p1
    if (!this.gopastInF(VOWELS) || !this.gopastOutF(VOWELS)) return;
    this.p2 = this.c; // setmark p2
  }

  /** shortv, evaluated at the cursor; does not move it. */
  private shortv(): boolean {
    const save = this.c;
    // ( non-v_WXY v non-v )
    if (this.outGroupingB(VOWELS_WXY) && this.inGroupingB(VOWELS) && this.outGroupingB(VOWELS)) {
      this.c = save;
      return true;
    }
    this.c = save;
    // or ( non-v v atlimit )
    if (this.outGroupingB(VOWELS) && this.inGroupingB(VOWELS) && this.c <= this.lb) {
      this.c = save;
      return true;
    }
    this.c = save;
    // or ( 'past' )
    const ok = this.eqB("past");
    this.c = save;
    return ok;
  }

  step1a(): void {
    // try ( [substring] among ( ''' ''s' ''s'' (delete) ) )
    this.ket = this.c;
    if (this.amongB(STEP1A_APOS) !== null) {
      this.bra = this.c;
      this.sliceFrom("");
    }
    this.c = this.l;
    this.ket = this.c;
    const m = this.amongB(STEP1A);
    if (m === null) return;
    this.bra = this.c;
    switch (m) {
      case "sses":
        this.sliceFrom("ss");
        return;
      case "ied":
      case "ies":
        // (hop 2 <-'i') or <-'ie'
        this.sliceFrom(this.c - 2 >= this.lb ? "i" : "ie");
        return;
      case "s": {
        // (next gopast v delete)
        if (this.c <= this.lb) return;
        this.c--;
        if (this.gopastInB(VOWELS)) this.sliceFrom("");
        return;
      }
      default: // 'us' 'ss': no change
        return;
    }
  }

  step1b(): void {
    this.ket = this.c;
    const m = this.amongB(STEP1B);
    if (m === null) return; // unreachable: '' always matches
    this.bra = this.c;
    if (m === "eed" || m === "eedly") {
      // do ( R1 among('proc' 'exc' 'succ' (atlimit)) or (<-'ee') )
      if (this.r1) {
        const save = this.c;
        const pre = this.amongB(STEP1B_EEDLY);
        const keep = pre !== null && this.c <= this.lb;
        this.c = save;
        if (!keep) this.sliceFrom("ee");
      }
      return;
    }
    if (m === "") return; // '' ()
    if (m === "ing") {
      const save = this.c;
      const sub = this.amongB(STEP1B_ING);
      if (sub === "y") {
        // test(non-v atlimit) ] <-'ie'
        const yPos = this.c;
        if (this.outGroupingB(VOWELS) && this.c <= this.lb) {
          this.c = yPos;
          this.bra = this.c;
          this.sliceFrom("ie");
          return;
        }
      } else if (sub !== null && this.c <= this.lb) {
        return; // 'inn' 'out' ... (atlimit): leave the word alone
      }
      this.c = save; // the 'ing' action failed: fall through to the general rule
    }
    // or ( test gopast v delete ... ) for 'ed' 'edly' 'ing' 'ingly'
    const save = this.c;
    if (!this.gopastInB(VOWELS)) return;
    this.c = save;
    this.sliceFrom(""); // delete the suffix; the cursor is now at the end of the word
    // [] test ( substring among(...) )
    this.ket = this.c;
    this.bra = this.c;
    const end = this.c;
    const d = this.amongB(STEP1B_DOUBLE);
    if (d === "at" || d === "bl" || d === "iz") {
      // (fail(<- 'e'))
      this.c = end;
      this.sliceFrom("e");
      return;
    }
    if (d === "") {
      // (fail(atmark p1 test shortv <- 'e'))
      this.c = end;
      if (this.c === this.p1 && this.shortv()) this.sliceFrom("e");
      return;
    }
    if (d !== null) {
      // double consonant: (not (aeo atlimit))
      const afterDouble = this.c;
      const aeoAtLimit = this.inGroupingB(AEO) && this.c <= this.lb;
      this.c = afterDouble;
      if (aeoAtLimit) return;
      // [next] delete: drop the last character
      this.c = end;
      this.ket = this.c;
      this.c--;
      this.bra = this.c;
      this.sliceFrom("");
    }
  }

  step1c(): void {
    // ['y' or 'Y'] non-v not atlimit <-'i'
    this.ket = this.c;
    const last = this.ch(this.c - 1);
    if (this.c <= this.lb || (last !== "y" && last !== "Y")) return;
    this.c--;
    this.bra = this.c;
    if (!this.outGroupingB(VOWELS)) return;
    if (this.c <= this.lb) return;
    this.sliceFrom("i");
  }

  step2(): void {
    this.ket = this.c;
    const m = this.amongB(STEP2_KEYS);
    if (m === null) return;
    this.bra = this.c;
    if (!this.r1) return;
    const rep = STEP2.get(m);
    if (rep !== null && rep !== undefined) {
      this.sliceFrom(rep);
    } else if (m === "ogi") {
      if (this.eqB("l")) this.sliceFrom("og");
    } else if (m === "li") {
      if (this.inGroupingB(VALID_LI)) this.sliceFrom("");
    }
  }

  step3(): void {
    this.ket = this.c;
    const m = this.amongB(STEP3_KEYS);
    if (m === null) return;
    this.bra = this.c;
    if (!this.r1) return;
    const rep = STEP3.get(m);
    if (rep !== null && rep !== undefined) this.sliceFrom(rep);
    else if (this.r2) this.sliceFrom(""); // 'ative' (R2 delete)
  }

  step4(): void {
    this.ket = this.c;
    const m = this.amongB(STEP4);
    if (m === null) return;
    this.bra = this.c;
    if (!this.r2) return;
    if (m === "ion") {
      // ('s' or 't' delete)
      const prev = this.ch(this.c - 1);
      if (this.c > this.lb && (prev === "s" || prev === "t")) this.sliceFrom("");
      return;
    }
    this.sliceFrom("");
  }

  step5(): void {
    this.ket = this.c;
    const m = this.amongB(STEP5);
    if (m === null) return;
    this.bra = this.c;
    if (m === "e") {
      // (R2 or (R1 not shortv) delete)
      if (this.r2 || (this.r1 && !this.shortv())) this.sliceFrom("");
      return;
    }
    // 'l' (R2 'l' delete)
    if (this.r2 && this.c > this.lb && this.ch(this.c - 1) === "l") this.sliceFrom("");
  }

  postlude(): void {
    if (this.yFound) this.s = this.s.replaceAll("Y", "y");
  }

  /** backwards ( do Step_1a ... do Step_5 ): each `do` restarts at the current end. */
  backwards(): void {
    this.lb = 0;
    const steps = [
      this.step1a,
      this.step1b,
      this.step1c,
      this.step2,
      this.step3,
      this.step4,
      this.step5,
    ];
    for (const step of steps) {
      this.c = this.l;
      step.call(this);
    }
  }
}

/**
 * Stem one lowercase English word (`a-z` and `'`) with Snowball English.
 * Words shorter than 3 characters are returned unchanged, as in the reference.
 */
export function stem(word: string): string {
  const exception = EXCEPTIONS.get(word); // exception1: [substring] atlimit among(...)
  if (exception !== undefined) return exception;
  if (word.length < 3) return word; // not hop 3
  const z = new SnowballEnglish(word);
  z.prelude();
  z.markRegions();
  z.backwards();
  z.postlude();
  return z.s;
}
