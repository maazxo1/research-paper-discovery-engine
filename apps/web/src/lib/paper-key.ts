import { parsePaperKey } from "@rpde/index-format";

/** Turns what people paste (DOI URLs, arXiv URLs, bare W-ids) into a paper key, or null. */
export function toPaperKey(input: string): string | null {
  const s = input.trim();
  const arxivUrl = /arxiv\.org\/(?:abs|pdf)\/([^\s?#]+?)(?:\.pdf)?(?:[?#].*)?$/i.exec(s);
  if (arxivUrl) return `arxiv:${arxivUrl[1]}`;
  if (/^\d{4}\.\d{4,5}(v\d+)?$/.test(s)) return `arxiv:${s}`;
  if (parsePaperKey(s) === null) return null;
  const doi = /^(?:doi:|https?:\/\/(?:dx\.)?doi\.org\/)?(10\.\d{4,9}\/\S+)$/i.exec(s);
  if (doi) return `doi:${doi[1]}`;
  return s;
}
