import { describe, expect, it } from "vitest";
import { dist, splitJsonObjects } from "../src/json-stream.js";
import { failureOf, keywordQuery } from "../src/probe.js";

describe("wrangler tail stream", () => {
  it("splits pretty-printed objects, across chunk boundaries", () => {
    const a = JSON.stringify(
      { cpuTime: 3, event: { request: { url: "https://x/v1/search?q=}" } } },
      null,
      2,
    );
    const b = JSON.stringify({ cpuTime: 5, logs: ['a "quoted" {brace}'] }, null, 2);
    const stream = `${a}\n${b}\n`;
    const cut = a.length + 7; // inside the second object
    const first = splitJsonObjects(stream.slice(0, cut));
    expect(first.objects).toEqual([JSON.parse(a)]);
    const second = splitJsonObjects(first.rest + stream.slice(cut));
    expect(second.objects).toEqual([JSON.parse(b)]);
    expect(second.rest).toBe("");
  });

  it("skips banner text between objects", () => {
    const r = splitJsonObjects('Connected to rpde, waiting for logs...\n{"cpuTime":1}\n');
    expect(r.objects).toEqual([{ cpuTime: 1 }]);
  });
});

describe("probe helpers", () => {
  it("builds three-word keyword queries from a question", () => {
    expect(
      keywordQuery("Are there papers on compressing pretrained language models with distillation?"),
    ).toBe("distillation compressing pretrained");
  });

  it("summarises distributions", () => {
    const d = dist([5, 1, 3, 2, 4]);
    expect([d.n, d.p50, d.max]).toEqual([5, 3, 5]);
    expect(Number.isNaN(dist([]).p50)).toBe(true);
  });
});

describe("failureOf", () => {
  it("labels problem responses by their type", () => {
    expect(failureOf(503, { type: "https://rpde.dev/problems/index-unavailable" }, "")).toBe(
      "503 index-unavailable",
    );
  });
  it("labels Cloudflare error pages by their code", () => {
    expect(failureOf(503, {}, "<title>Worker exceeded resource limits</title> Error 1102")).toBe(
      "503 cloudflare-1102",
    );
  });
  it("falls back to the status", () => {
    expect(failureOf(500, {}, "oops")).toBe("500");
  });
});

describe("failureOf on plain-text Cloudflare errors", () => {
  it("reads 'error code: 1102'", () => {
    expect(failureOf(503, {}, "error code: 1102")).toBe("503 cloudflare-1102");
  });
});
