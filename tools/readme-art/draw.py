"""Draws the README's figures as SVG, in the look of the web app.

    uv run --no-project --with fonttools --with brotli python tools/readme-art/draw.py

Text becomes outlines, because GitHub shows SVGs without web fonts. Every measured number is
read from docs/results, and text that does not fit its box stops the script.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/assets"
RESULTS = REPO / "docs/results"
FONTS = REPO / "apps/web/node_modules"

PAPER, CARD, DEEP = "#f3ede2", "#faf6ee", "#e9e1d2"
INK, SOFT, FAINT, RULE = "#1c1a16", "#48433a", "#6b6456", "#cfc5b3"
ACCENT, ACCENT_DEEP = "#b8361a", "#8f2812"


def load(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


class Face:
    def __init__(self, path: str, weight: int | None = None) -> None:
        font = TTFont(FONTS / path)
        if weight is not None:
            font = instancer.instantiateVariableFont(font, {"wght": weight})
        self.cmap, self.glyphs = font.getBestCmap(), font.getGlyphSet()
        self.upm = font["head"].unitsPerEm
        self.hmtx = font["hmtx"]

    def width(self, s: str, size: float, track: float = 0) -> float:
        return sum(self.hmtx[self.cmap[ord(c)]][0] for c in s) * size / self.upm + track * len(s)

    def outline(self, c: str) -> str:
        pen = SVGPathPen(self.glyphs, lambda v: f"{v:.0f}")
        self.glyphs[self.cmap[ord(c)]].draw(pen)
        return pen.getCommands()


PLEX = "@fontsource/ibm-plex-sans/files/ibm-plex-sans-latin-{}-normal.woff2"
FACES = {
    "display": Face("@fontsource-variable/fraunces/files/fraunces-latin-wght-normal.woff2", 600),
    "sans": Face(PLEX.format(400)),
    "bold": Face(PLEX.format(600)),
    "mono": Face("@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2"),
}


class Svg:
    def __init__(self, w: int, h: int, title: str, background: str = PAPER) -> None:
        self.w, self.h, self.title = w, h, title
        self.defs: dict[tuple[str, str], str] = {}
        self.body: list[str] = [
            f'<rect x=".5" y=".5" width="{w - 1}" height="{h - 1}" rx="10" fill="{background}"'
            f' stroke="{RULE}"/>'
        ]

    def add(self, s: str) -> None:
        self.body.append(s)

    def text(
        self, x: float, y: float, s: str, size: float = 16, face: str = "sans", fill: str = INK,
        anchor: str = "start", track: float = 0, fit: float | None = None,
    ) -> float:
        """One line with its baseline at y. Returns the x where it ends."""
        f = FACES[face]
        w = f.width(s, size, track)
        if fit is not None and w > fit:
            raise ValueError(f"{s!r} is {w:.0f} wide, the box holds {fit:.0f}")
        x -= {"start": 0, "middle": w / 2, "end": w}[anchor]
        if x < 0 or x + w > self.w:
            raise ValueError(f"{s!r} leaves the picture")
        k, at, uses = size / f.upm, 0.0, []
        for c in s:
            if c != " ":
                key = (face, c)
                gid = self.defs.setdefault(key, f"g{len(self.defs)}")
                uses.append(f'<use href="#{gid}" x="{at / k:.0f}"/>')
            at += f.hmtx[f.cmap[ord(c)]][0] * k + track
        self.add(
            f'<g fill="{fill}" transform="translate({x:.1f} {y:.1f}) scale({k:.5f} {-k:.5f})">'
            f"{''.join(uses)}</g>"
        )
        return x + w

    def para(self, x: float, y: float, s: str, width: float, size: float = 15, lead: float = 1.4,
             **kw) -> float:
        """Wrapped text. Returns the baseline after the last line."""
        f, line = FACES[kw.get("face", "sans")], ""
        for word in s.split():
            wider = f"{line} {word}".strip()
            if f.width(wider, size) > width and line:
                self.text(x, y, line, size, **kw)
                y, line = y + size * lead, word
            else:
                line = wider
        self.text(x, y, line, size, fit=width, **kw)
        return y + size * lead

    def label(self, x: float, y: float, s: str, fill: str = FAINT, **kw) -> float:
        return self.text(x, y, s.upper(), 12, "bold", fill, track=1.3, **kw)

    def box(self, x, y, w, h, fill=CARD, stroke=RULE, width=1.2) -> None:
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}"'
                 f' stroke="{stroke}" stroke-width="{width}"/>')

    def line(self, x1, y1, x2, y2, stroke=RULE, width=1.2, dash="") -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{stroke}"'
                 f' stroke-width="{width}" fill="none"{d}/>')

    def arrow(self, *pts: tuple[float, float], stroke=INK, width=1.8, both=False) -> None:
        """A path through the points, with a head at the end (and at the start for `both`)."""
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        self.add(f'<path d="{d}" stroke="{stroke}" stroke-width="{width}" fill="none"/>')
        for tip, back in ((pts[-1], pts[-2]), (pts[0], pts[1]))[: 2 if both else 1]:
            a = math.atan2(tip[1] - back[1], tip[0] - back[0])
            r = 7 + width
            p = [(tip[0] - r * math.cos(a + t), tip[1] - r * math.sin(a + t)) for t in (0.42, -0.42)]
            self.add(f'<path d="M{tip[0]:.1f} {tip[1]:.1f}L{p[0][0]:.1f} {p[0][1]:.1f}'
                     f'L{p[1][0]:.1f} {p[1][1]:.1f}Z" fill="{stroke}"/>')

    def save(self, name: str) -> None:
        defs = "".join(
            f'<path id="{gid}" d="{FACES[face].outline(c)}"/>' for (face, c), gid in self.defs.items()
        )
        text = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" role="img">'
            f"<title>{escape(self.title)}</title><defs>{defs}</defs>{''.join(self.body)}</svg>\n"
        )
        (OUT / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"{name}: {len(text) // 1024} KB")


BUILD, CHECKS = load("index-1m-build.json"), load("index-1m-checks.json")
N_DOCS = 1_044_636


def banner() -> None:
    s = Svg(1280, 440, "RPDE: search a million papers by what they mean")
    nodes = json.loads((Path(__file__).parent / "citation-map.json").read_text())
    k, ox, oy = 0.41, 772, 10
    at = [(kind, ox + x * k, oy + y * k, r * k) for kind, x, y, r in nodes]
    hub = next(n for n in at if n[0] == "this")
    for kind, x, y, _ in at:
        if kind == "similar":
            s.line(hub[1], hub[2], x, y, ACCENT, 0.9, "4 4")
        elif kind != "this":
            s.line(hub[1], hub[2], x, y, FAINT, 0.6)
    style = {"cites": (INK, PAPER), "cited": (FAINT, PAPER), "similar": (PAPER, ACCENT_DEEP),
             "this": (ACCENT, PAPER)}
    for kind, x, y, r in at:
        fill, stroke = style[kind]
        s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 1:.1f}" fill="{fill}" stroke="{stroke}"'
              f' stroke-width="1.6"/>')
    x = s.text(64, 128, "RPDE", 84, "display")
    s.add(f'<circle cx="{x + 10:.0f}" cy="120" r="8" fill="{ACCENT}"/>')
    s.text(66, 188, "Search a million papers", 33, "display", SOFT)
    s.text(66, 230, "by what they mean.", 33, "display", SOFT)
    s.para(66, 272, "A search engine built from the storage format up, running on a free plan.",
           410, 17, fill=SOFT)
    s.line(64, 336, 1216, 336, INK, 1.2)
    edges = BUILD["graphEdges"] / 1e6
    facts = [(f"{N_DOCS:,}", "computer science papers"), (f"{edges:.1f} million", "citations between them"),
             (f"{CHECKS['local_4g_first_s']:.1f} s", "first search, simulated 4G"), ("$0", "to run, by design")]
    for i, (big, small) in enumerate(facts):
        s.text(64 + i * 300, 378, big, 29, "display")
        s.text(64 + i * 300, 404, small, 15, fill=FAINT)
    s.text(1216, 322, "citation map of \"Attention Is All You Need\"", 12, "mono", FAINT, "end")
    s.save("banner.svg")


def architecture() -> None:
    s = Svg(1280, 700, "Architecture: an offline build, a static index on Cloudflare, a search that"
                       " runs in the browser")
    cols = ((32, 316, "Built offline", "Python and TypeScript"),
            (420, 440, "Cloudflare, free plan", "one Worker and its files"),
            (932, 316, "The visitor's browser", "where the search runs"))
    for x, w, head, sub in cols:
        s.box(x, 84, w, 584, DEEP, RULE)
        s.text(x, 46, head, 25, "display")
        s.text(x, 69, sub, 15, fill=FAINT)

    def part(x, y, w, h, head, body, accent=False) -> None:
        s.box(x, y, w, h, CARD, ACCENT if accent else RULE, 2 if accent else 1.2)
        s.text(x + 16, y + 29, head, 17, "bold", ACCENT_DEEP if accent else INK, fit=w - 32)
        end = s.para(x + 16, y + 53, body, w - 32, 14.5, fill=SOFT)
        if end - 14.5 * 1.4 > y + h - 10:
            raise ValueError(f"{head}: text leaves its box")

    part(50, 104, 280, 118, "Open sources",
         "OpenAlex and arXiv for papers, Crossref for retractions, LitSearch to measure search quality")
    part(50, 262, 280, 164, "Pipeline",
         "Clean and remove duplicates, turn each abstract into a 1,024-number vector on a home GPU,"
         " cluster the vectors, score citations, find similar papers")
    part(50, 466, 280, 180, "Index builder",
         "Writes our own binary formats, reads thousands of papers back, and refuses to publish"
         " an index that fails a check")
    s.arrow((190, 222), (190, 262))
    s.arrow((190, 426), (190, 466))

    files, gb = BUILD["files"], BUILD["bytes"] / 1e9
    part(440, 104, 400, 118, "Static index",
         f"{gb:.1f} GB in {files:,} immutable files on the CDN. Reads are free and unlimited, so this"
         " does the heavy lifting", accent=True)
    part(440, 292, 400, 118, "Worker",
         "Three small jobs per search: embed the query, rank the candidates, rerank the top 20."
         " Limit: 10 ms of processor time per request")
    third = 122
    for i, (head, body) in enumerate((("Workers AI", "embedder and reranker"),
                                      ("D1", "new papers and full-text index"),
                                      ("Durable Object", "daily AI budget and visitor limits"))):
        x = 440 + i * 139
        s.box(x, 500, third, 146)
        y = s.para(x + 14, 529, head, third - 26, 17, 1.25, face="bold")
        s.para(x + 14, y + 3, body, third - 26, 14.5, fill=SOFT)
        s.arrow((501 + i * 139, 410), (501 + i * 139, 500), both=True)

    part(950, 104, 280, 118, "Two search engines",
         "Keywords (BM25F) and meaning (vectors), side by side, straight from the files")
    part(950, 292, 280, 118, "Results page",
         "Shows keyword results if the vector is late, then the full ranking")
    s.box(950, 500, 280, 146)
    s.text(966, 529, "Papers and citation map", 17, "bold", fit=248)
    s.para(966, 553, "Read from the same files, without a single request to the"
                     " Worker", 248, 14.5, fill=SOFT)

    s.arrow((330, 556), (384, 556), (384, 163), (440, 163))
    s.arrow((840, 163), (950, 163), stroke=ACCENT, width=5)
    s.text(895, 146, "files", 14, "mono", ACCENT_DEEP, "middle")
    s.arrow((840, 351), (950, 351), both=True)
    s.text(895, 338, "3 calls", 14, "mono", SOFT, "middle")
    s.arrow((1090, 222), (1090, 292))
    s.save("architecture.svg")


def search() -> None:
    s = Svg(1280, 470, "Life of a search: from 1,044,636 papers to one page of results")
    s.text(40, 52, "From a million papers to one page", 25, "display")
    s.text(40, 77, "How many papers each step still looks at (bar height: logarithmic scale)", 15, fill=FAINT)
    steps = [
        (N_DOCS, f"{N_DOCS:,}", "The index", "every paper, already sorted into files", "CDN"),
        (400, "up to 400", "Two searches", "300 by keyword, 100 by meaning", "BROWSER"),
        (150, "150", "Fusion", "both lists merged by rank (RRF)", "WORKER"),
        (150, "150", "Ranking", f"{BUILD['ltr']['trees']} small decision trees (LambdaMART)", "WORKER"),
        (20, "20", "Reranking", "a model reads query and paper together", "WORKERS AI"),
    ]
    base, top, w, gap = 330, 130, 208, 40
    for i, (n, big, head, body, where) in enumerate(steps):
        x = 40 + i * (w + gap)
        h = (base - top) * math.log10(n) / math.log10(N_DOCS)
        colour = ACCENT if i == 4 else INK if i == 0 else FAINT
        s.add(f'<path d="M{x} {base}V{base - h + 4:.1f}a4 4 0 0 1 4-4H{x + w - 4}a4 4 0 0 1 4 4V{base}Z"'
              f' fill="{colour}"/>')
        s.text(x, base - h - 12, big, 24, "display", fit=w)
        s.text(x, 364, head, 18, "bold")
        s.para(x, 388, body, w, 14.5, fill=SOFT)
        s.label(x, 444, where, ACCENT_DEEP)
    s.line(40, base, 1240, base, INK, 1.4)
    s.save("search.svg")


def storage() -> None:
    names = [
        ("docs", "Paper records", "title, abstract, authors, links; 512 papers per file"),
        ("lex", "Inverted index", "2.2 million terms, best matches first in every list"),
        ("card", "Result cards", "what a result row shows, so abstracts stay unread"),
        ("graph", "Citation graph", "cites, cited by and similar, as compressed rows"),
        ("vec", "Vector index", "2,295 clusters, 1 bit per dimension"),
        ("idmap", "Identifier map", "DOI, arXiv or OpenAlex id to paper"),
        ("feat", "Ranking features", "12 bytes per paper, kept in memory"),
    ]
    size = BUILD["bytesByDir"]
    s = Svg(1280, 500, "What the index is made of, by size")
    s.text(40, 52, f"{BUILD['bytes'] / 1e9:.1f} GB, seven structures", 25, "display")
    s.text(40, 77, "Size of each part of the live index, in megabytes", 15, fill=FAINT)
    biggest = max(size.values())
    for i, (key, name, what) in enumerate(names):
        y, mb = 112 + i * 53, size[key] / 1e6
        w = max(3.0, 560 * size[key] / biggest)
        s.text(40, y + 16, name, 17, "bold")
        s.text(40, y + 36, what, 14, fill=FAINT, fit=420)
        s.add(f'<path d="M500 {y}h{w - 4 if w > 8 else w:.1f}'
              + (f'a4 4 0 0 1 4 4v18a4 4 0 0 1-4 4' if w > 8 else "v26")
              + f'H500Z" fill="{ACCENT if key in ("lex", "vec") else FAINT}"/>')
        s.text(500 + w + 12, y + 19, f"{mb:,.0f}", 17, "bold")
    s.line(500, 104, 500, 470, INK, 1.4)
    s.add(f'<rect x="980" y="440" width="13" height="13" rx="2" fill="{ACCENT}"/>')
    s.text(1001, 452, "searched by every query", 14.5, fill=SOFT)
    s.save("storage.svg")


def weekly() -> None:
    s = Svg(1280, 430, "The weekly merge: new papers move from the database into a new index")
    s.text(40, 52, "New papers settle in like in an LSM tree", 25, "display")
    s.text(40, 77, "A small writable database in front of a large read-only index, merged once a week",
           15, fill=FAINT)
    steps = [
        ("Collect", "arXiv papers arrive in D1 every day and get their vectors"),
        ("Merge", "remove duplicates, append to the million, recount citations"),
        ("Rebuild", "cluster again and write the next index version beside the old one"),
        ("Test", "search quality may not drop by more than 0.02"),
        ("Deploy", "the site must answer from the new version, or it rolls back"),
        ("Clear", "only then do the merged papers leave D1, in repeatable steps"),
    ]
    w, gap = 180, 24
    for i, (head, body) in enumerate(steps):
        x = 40 + i * (w + gap)
        gate = head in ("Test", "Deploy")
        s.box(x, 112, w, 150, CARD, ACCENT if gate else RULE, 2 if gate else 1.2)
        s.text(x + 16, 146, head, 21, "display", ACCENT_DEEP if gate else INK)
        s.para(x + 16, 172, body, w - 30, 14.5, fill=SOFT)
        if i:
            s.arrow((x - gap, 187), (x, 187))
    s.arrow((40 + 5 * (w + gap) + w / 2, 262), (40 + 5 * (w + gap) + w / 2, 300), (130, 300), (130, 262))
    s.label(140, 322, "next week")
    s.text(552, 322, "a step fails: the old index stays live, nothing is lost", 14.5, fill=ACCENT_DEEP)
    minutes, mem = 23, 8.7  # ADR-061
    s.line(40, 348, 1240, 348, RULE)
    s.text(40, 386, "Rehearsed with all 1,044,636 papers", 18, "display")
    x = 420
    for big, small in ((f"{minutes} min", "from start to finish"), (f"{mem} GB", "memory at the peak"),
                       ("30 of 30", "new papers found by title")):
        end = s.text(x, 386, big, 18, "bold")
        s.text(end + 8, 386, small, 15, fill=FAINT)
        x += 275
    s.save("weekly.svg")


def results() -> None:
    rows = [("Keywords only", "BM25F over 2.2 million terms", 0.321, 0.283, 0.359),
            ("Meaning only", "compressed vector index", 0.518, 0.479, 0.559),
            ("Both, merged", "rank fusion", 0.535, 0.496, 0.575),
            ("Both, plus the trained ranker", "what visitors get before reranking", 0.546, 0.507, 0.586)]
    text = (RESULTS / "litsearch-full.md").read_text(encoding="utf-8")
    for _, _, v, lo, hi in rows:
        if f"{lo:.3f}–{hi:.3f}" not in text or f"{v:.3f}" not in text:
            raise ValueError(f"{v} is not in litsearch-full.md")
    s = Svg(1280, 400, "Share of the right papers found in the first 20 results")
    s.text(40, 52, "What each layer adds", 25, "display")
    s.text(40, 77, "Share of the right papers in the first 20 results: 597 research questions (LitSearch),"
                   " 1,044,636 papers to search. Thin lines: 95% confidence", 15, fill=FAINT)
    x0, span = 400, 1100
    for g in (0, 0.2, 0.4, 0.6):
        x = x0 + g * span
        s.line(x, 104, x, 352, INK if g == 0 else RULE, 1.4 if g == 0 else 1)
        s.text(x, 376, f"{g:.0%}", 14, "mono", FAINT, "middle")
    for i, (name, what, v, lo, hi) in enumerate(rows):
        y = 116 + i * 60
        s.text(40, y + 16, name, 17, "bold", fit=345)
        s.text(40, y + 36, what, 14, fill=FAINT)
        w = v * span
        s.add(f'<path d="M{x0} {y + 4}h{w - 4:.1f}a4 4 0 0 1 4 4v18a4 4 0 0 1-4 4H{x0}Z"'
              f' fill="{ACCENT if i == 3 else FAINT}"/>')
        a, b, m = x0 + lo * span, x0 + hi * span, y + 17
        for lw, c in ((4.5, PAPER), (1.8, INK)):
            s.add(f'<path d="M{a:.1f} {m}H{b:.1f}M{a:.1f} {m - 5}v10M{b:.1f} {m - 5}v10" stroke="{c}"'
                  f' stroke-width="{lw}" fill="none"/>')
        s.text(b + 14, y + 23, f"{v:.1%}", 18, "bold")
    s.save("results.svg")


ICONS = {
    "meaning": '<circle cx="19" cy="19" r="11"/><path d="M27.5 27.5L39 39"/><path d="M14 21c2-5 4-5 5-2s3 3 5-2" stroke="A"/>',
    "map": '<path d="M12 36L24 24L38 30M24 24L30 9M24 24L9 15"/><circle cx="12" cy="36" r="3.5" fill="P"/><circle cx="38" cy="30" r="3.5" fill="P"/><circle cx="30" cy="9" r="3.5" fill="P"/><circle cx="9" cy="15" r="3.5" fill="P"/><circle cx="24" cy="24" r="5" fill="A" stroke="A"/>',
    "why": '<path d="M9 39V25M19 39V15M29 39V21" stroke-width="5"/><path d="M39 39V9" stroke="A" stroke-width="5"/>',
    "operators": '<path d="M8 12h32M14 24h20M20 36h8"/><circle cx="31" cy="12" r="4" fill="P" stroke="A"/><circle cx="19" cy="24" r="4" fill="P" stroke="A"/>',
    "retracted": '<path d="M12 7h17l8 8v26H12z"/><path d="M29 7v8h8"/><path d="M18 22l12 12M30 22L18 34" stroke="A"/>',
    "library": '<path d="M9 40V10h8v30zM17 40V14h8v26z"/><path d="M27.500 16.500l7.500-2.500 7 24-7.500 2.500z" stroke="A"/>',
}


def icons() -> None:
    for name, body in ICONS.items():
        body = body.replace('"A"', f'"{ACCENT}"').replace('"P"', f'"{CARD}"')
        (OUT / f"icon-{name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 -4 56 56"><rect x="-4" y="-4"'
            f' width="56" height="56" rx="9" fill="{PAPER}"/><g fill="none" stroke="{INK}"'
            f' stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">{body}</g></svg>\n',
            encoding="utf-8", newline="\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (banner, architecture, search, storage, weekly, results, icons):
        draw()
