/**
 * Where a paper can be read in full: a free copy when there is one, else the publisher's page.
 * The index holds abstracts only, so every "read" action leaves the site.
 */

export interface FullText {
  readonly url: string;
  /** False: the publisher's page, which may ask for a subscription. */
  readonly free: boolean;
}

export interface FullTextSources {
  readonly oaUrl: string | null;
  readonly arxiv: string | null;
  readonly doi: string | null;
}

/** DOIs may hold `#`, `?` or `<`, which would end or break the path if left as they are. */
export function doiUrl(doi: string): string {
  return `https://doi.org/${doi.split("/").map(encodeURIComponent).join("/")}`;
}

/** Only web addresses: the link comes from third-party metadata. */
function webUrl(raw: string | null): string | null {
  if (raw === null || !URL.canParse(raw)) return null;
  return /^https?:$/.test(new URL(raw).protocol) ? raw : null;
}

export function fullText(p: FullTextSources): FullText | null {
  const oa = webUrl(p.oaUrl);
  if (oa !== null) return { url: oa, free: true };
  if (p.arxiv) return { url: `https://arxiv.org/pdf/${p.arxiv}`, free: true };
  if (p.doi) return { url: doiUrl(p.doi), free: false };
  return null;
}
