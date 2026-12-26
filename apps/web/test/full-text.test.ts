import { describe, expect, it } from "vitest";
import { doiUrl, fullText } from "../src/lib/full-text.js";

const none = { oaUrl: null, arxiv: null, doi: null };

describe("where a paper can be read in full", () => {
  it("prefers the open-access copy, then arXiv, then the publisher", () => {
    const all = { oaUrl: "https://example.org/a.pdf", arxiv: "2401.00001", doi: "10.1/x" };
    expect(fullText(all)).toEqual({ url: "https://example.org/a.pdf", free: true });
    expect(fullText({ ...all, oaUrl: null })).toEqual({
      url: "https://arxiv.org/pdf/2401.00001",
      free: true,
    });
    expect(fullText({ ...none, doi: "10.1/x" })).toEqual({
      url: "https://doi.org/10.1/x",
      free: false,
    });
    expect(fullText(none)).toBeNull();
    expect(fullText({ oaUrl: "", arxiv: "", doi: "" })).toBeNull();
  });

  it("never follows an address that is not http or https", () => {
    for (const oaUrl of ["javascript:alert(1)", "data:text/html,x", "ftp://a/b", "not a url"]) {
      expect(fullText({ ...none, oaUrl })).toBeNull();
    }
  });

  it("escapes characters that would cut a DOI short, and keeps its slashes", () => {
    expect(doiUrl("10.1002/(sici)1097<1::aid#3>3.0.co;2-?")).toBe(
      "https://doi.org/10.1002/(sici)1097%3C1%3A%3Aaid%233%3E3.0.co%3B2-%3F",
    );
  });
});
