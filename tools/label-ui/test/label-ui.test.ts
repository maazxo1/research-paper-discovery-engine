import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { app } from "../src/server.js";
import { AuditStore } from "../src/store.js";

const pairs = [
  { id: "a", query: "q1", title: "T1", abstract: "A1" },
  { id: "b", query: "q2", title: "T2", abstract: "" },
  { id: "c", query: "q3", title: "T3", abstract: "A3" },
];

function files() {
  const dir = mkdtempSync(join(tmpdir(), "label-ui-"));
  const p = join(dir, "audit.jsonl");
  writeFileSync(p, `${pairs.map((x) => JSON.stringify(x)).join("\n")}\n`);
  return { pairs: p, labels: join(dir, "human-labels.jsonl") };
}

const fixed = () => new Date("2026-12-24T10:00:00Z");

describe("AuditStore", () => {
  it("appends labels, the last one per pair wins, and resumes from the file", () => {
    const f = files();
    const s = new AuditStore(f.pairs, f.labels, fixed);
    expect(s.firstOpen()).toBe(0);
    s.label("a", 3);
    s.label("b", 1);
    s.label("a", 2); // relabel: appended, not edited
    expect(readFileSync(f.labels, "utf8").trim().split("\n")).toHaveLength(3);
    const again = new AuditStore(f.pairs, f.labels);
    expect([again.grade("a"), again.grade("b"), again.grade("c")]).toEqual([2, 1, null]);
    expect(again.done).toBe(2);
    expect(again.firstOpen()).toBe(2);
  });

  it("refuses unknown pairs, bad grades and malformed or duplicate input", () => {
    const f = files();
    const s = new AuditStore(f.pairs, f.labels, fixed);
    expect(() => s.label("zz", 1)).toThrow(RangeError);
    for (const g of [4, -1, 1.5, "2", null, true])
      expect(() => s.label("a", g)).toThrow(RangeError);
    writeFileSync(f.pairs, `${JSON.stringify(pairs[0])}\n${JSON.stringify(pairs[0])}\n`);
    expect(() => new AuditStore(f.pairs, f.labels)).toThrow(/duplicate/);
    writeFileSync(f.pairs, '{"id": 1}\n');
    expect(() => new AuditStore(f.pairs, f.labels)).toThrow(/not a pair/);
  });
});

describe("server", () => {
  let close: (() => void) | null = null;
  afterEach(() => close?.());

  async function start() {
    const f = files();
    const server = app(new AuditStore(f.pairs, f.labels, fixed));
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    close = () => server.close();
    const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    return { base, f };
  }

  it("serves the page, the next open pair, and saves posted grades", async () => {
    const { base, f } = await start();
    const page = await fetch(`${base}/`);
    expect(page.headers.get("content-type")).toMatch(/text\/html/);
    expect(await page.text()).toContain("Relevance audit");
    const first = await (await fetch(`${base}/api/pair`)).json();
    expect(first).toMatchObject({ at: 0, total: 3, done: 0, pair: pairs[0], grade: null });
    const post = await fetch(`${base}/api/label`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ id: "a", grade: 3 }),
    });
    expect(await post.json()).toMatchObject({ ok: true, done: 1 });
    expect(await (await fetch(`${base}/api/pair?at=0`)).json()).toMatchObject({ grade: 3 });
    expect(((await (await fetch(`${base}/api/pair`)).json()) as { at: number }).at).toBe(1);
    expect(readFileSync(f.labels, "utf8")).toContain('"grade":3');
  });

  it("rejects bad input and cross-origin posts", async () => {
    const { base } = await start();
    const post = (body: string, headers: Record<string, string> = {}) =>
      fetch(`${base}/api/label`, {
        method: "POST",
        headers: { "content-type": "application/json", ...headers },
        body,
      });
    expect((await post('{"id":"a","grade":7}')).status).toBe(400);
    expect((await post("not json")).status).toBe(400);
    expect((await post("x".repeat(5000))).status).toBe(400);
    expect((await post('{"id":"a","grade":1}', { origin: "https://evil.example" })).status).toBe(
      403,
    );
    expect((await fetch(`${base}/api/pair?at=9`)).status).toBe(400);
    expect((await fetch(`${base}/nope`)).status).toBe(404);
  });
});
