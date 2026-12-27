"""Writes every number, table and figure of the report from docs/results/*.json, so the text
cannot disagree with the measurements.

    python report/make_tables.py        (only the standard library)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "docs" / "results"
OUT = HERE / "generated"

FILE_LIMIT = 20_000  # Workers Free: static files per version
SEARCH = ("/v1/search/embed", "/v1/search/rank", "/v1/search/rerank")


def load(name: str) -> Any:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def tex(s: object) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", str(s))


def num(n: float) -> str:
    return f"{n:,.0f}".replace(",", "{,}")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}\\%"


def p_value(p: float) -> str:
    return f"{p:.4f}" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def table(name: str, spec: str, head: list[str], rows: list[list[str]]) -> None:
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def data(name: str, rows: list[tuple[object, ...]]) -> None:
    text = "\n".join(" ".join(str(c) for c in r) for r in rows) + "\n"
    (OUT / f"{name}.dat").write_text(text, encoding="utf-8", newline="\n")


def index_tables(m: dict[str, str]) -> None:
    b = load("index-1m-build")
    lex = b["lexical"]
    m |= {
        "NTerms": num(lex["nTerms"]),
        "NPostings": num(lex["nPostings"] / 1e6),
        "NPruned": num(lex["nPruned"] / 1e6),
        "NPacks": num(lex["nPacks"]),
        "PackMedianKB": f"{lex['packBytes']['p50'] / 1024:.0f}",
        "NFiles": num(b["files"]),
        "FilesShare": pct(b["files"] / FILE_LIMIT, 0),
        "IndexGB": f"{b['bytes'] / 1e9:.2f}",
        "NCitations": f"{b['graphEdges'] / 1e6:.1f}",
        "NSimilar": f"{b['similarPairs'] / 1e6:.1f}",
        "NTrees": str(b["ltr"]["trees"]),
        "BuilderPeakGB": f"{b['peakRssBytes'] / 1e9:.1f}",
    }
    names = {
        "docs": "Paper records (title, abstract, links)",
        "lex": "Inverted index",
        "card": "Result cards",
        "graph": "Citation graph and similar papers",
        "vec": "Vector index",
        "idmap": "Identifier map",
        "suggest": "Autocomplete (unused, no longer built)",
        "feat": "Ranking features",
        "model": "Ranker",
    }
    sizes = sorted(b["bytesByDir"].items(), key=lambda kv: -kv[1])
    rows = [[names[k], f"{v / 1e6:.1f}", pct(v / b["bytes"])] for k, v in sizes]
    table("index-size", "lrr", ["Structure", "MB", "Share"], rows)

    post = load("postings-compression")
    m |= {"PostingsPacks": num(post["packs_sampled"]), "PostingsLists": num(post["posting_lists"])}
    rows = []
    for r in post["rows"]:
        label = "All" if r["segment_length"] == "all" else r["segment_length"].replace("-", "--")
        rows.append(
            [label, num(r["postings"])]
            + [f"{r['bits'][c]:.2f}" for c in ("varint", "bp128")]
            + [f"{r['decode_ns'][c]:.1f}" for c in ("varint", "bp128")]
        )
        if r["segment_length"] == "all":
            m["BitsVarint"], m["BitsBp"] = (f"{r['bits'][c]:.2f}" for c in ("varint", "bp128"))
            total = r["postings"]
    short = sum(r["postings"] for r in post["rows"] if r["segment_length"] in ("1-7", "8-127"))
    m["ShortSegmentShare"] = pct(short / total, 0)
    head = ["Segment length", "Postings", "Varint bits", "BP128 bits", "Varint ns", "BP128 ns"]
    table("postings", "lrrrrr", head, rows)


def vector_tables(m: dict[str, str]) -> None:
    r = load("ivf-recall")
    m |= {"NPapers": num(r["papers"]), "NClusters": num(r["clusters"])}
    rows = []
    for x in r["rows"]:
        rows.append(
            [
                str(x["probes"]),
                f"{x['kb_mean'] / 1024:.2f}",
                pct(x["at_10_in_100"]),
                pct(x["at_100_in_100"]),
            ]
        )
        if x["probes"] in (8, 24, 128):
            word = {8: "Eight", 24: "TwentyFour", 128: "Many"}[x["probes"]]
            m[f"Recall{word}"] = pct(x["at_10_in_100"])
            m[f"ProbeMB{word}"] = f"{x['kb_mean'] / 1024:.1f}"
    table("ivf", "rrrr", ["Clusters opened", "MB read", "Top 10 kept", "Top 100 kept"], rows)
    data(
        "ivf",
        [("mb", "ten", "hundred")]
        + [
            (x["kb_mean"] / 1024, 100 * x["at_10_in_100"], 100 * x["at_100_in_100"])
            for x in r["rows"]
        ],
    )


LITSEARCH = {
    "A3": "Keywords",
    "B": "Vectors, exact (reference)",
    "B1": "Vectors, clustered index",
    "C0": "Keywords and vectors, fused",
    "E": "Fused, then the learned ranker (served)",
    "F": "Served, plus citation expansion",
}


def quality_tables(m: dict[str, str]) -> None:
    full, sample = load("litsearch-full"), load("litsearch-sample")
    metrics = ("R@20", "nDCG@10", "R@100")
    rows = []
    for key, label in LITSEARCH.items():
        cells = [f"{src['rows'][key]['means'][x]:.3f}" for src in (sample, full) for x in metrics]
        rows.append([label, *cells])
    head = ["System", "R@20", "nDCG@10", "R@100", "R@20", "nDCG@10", "R@100"]
    table("litsearch", "lrrrrrr", head, rows)
    names = {**{k: v.split(" (")[0] for k, v in LITSEARCH.items()}, "C": "Fused, diversified"}
    rows = [
        [
            f"{names[c['base']]} $\\to$ {names[c['system']][0].lower()}{names[c['system']][1:]}",
            c["metric"],
            f"${c['delta']:+.3f}$",
            p_value(c["p_holm"]),
        ]
        for c in full["comparisons"]
    ]
    table("significance", "llrr", ["Comparison", "Metric", "Change", "$p$ (Holm)"], rows)
    old = sample["rows"]
    m |= {
        "NLitQueries": num(full["n_queries"]),
        "LitServedRecall": f"{full['rows']['E']['means']['R@20']:.3f}",
        "LitServedNdcg": f"{full['rows']['E']['means']['nDCG@10']:.3f}",
        "LitSampleNdcg": f"{old['E']['means']['nDCG@10']:.3f}",
        "LitSampleFused": f"{old['C0']['means']['nDCG@10']:.3f}",
        "LitCitationRanker": f"{old['E0']['means']['nDCG@10']:.3f}",
    }

    rows = []
    bake = load("embedder-bakeoff")["results"]
    for r in bake.values():
        rows.append(
            [tex(r["hf_name"])]
            + [f"{r['means'][x]:.3f}" for x in metrics]
            + [f"{r['neurons_per_1k_queries']:.0f}"]
        )
    table(
        "embedders",
        "lrrrr",
        ["Model", "R@20", "nDCG@10", "R@100", "Neurons per 1{,}000 searches"],
        rows,
    )

    gate = load("ranker-gate")
    labels = {
        "known_cited": ("Known papers found in the top 10", True),
        "known_low": ("Little-cited known papers found in the top 10", True),
        "graded": ("Topic quality, nDCG@10", False),
        "graded_low": ("Topic quality for little-cited papers, nDCG@10", False),
    }
    rows = []
    for key, (label, share) in labels.items():
        g = gate[key]
        fmt = pct if share else (lambda x: f"{x:.3f}")
        rows.append([label, str(g["n"]), fmt(g["before"]), fmt(g["after"]), p_value(g["p"])])
    table("ranker", "lrrrr", ["Check", "Searches", "Before", "After", "$p$"], rows)
    m |= {
        "KnownBefore": pct(gate["known_cited"]["before"]),
        "KnownAfter": pct(gate["known_cited"]["after"]),
    }

    rr = load("rerank-gate")
    m |= {
        "RerankAlpha": str(rr["alpha"]),
        "RerankBefore": f"{rr['gate']['overall_rrf']:.3f}",
        "RerankAfter": f"{rr['gate']['overall_ltr']:.3f}",
        "RerankP": p_value(rr["gate"]["p"]),
    }
    kinds = load("behaviour-1m")["kinds"]
    m |= {"TitleRate": pct(kinds["title"]["rate"]), "AuthorRate": pct(kinds["author"]["rate"], 0)}


def serving_tables(m: dict[str, str]) -> None:
    server, live, trial = (
        load("cloudflare-server-search"),
        load("index-1m-live-cpu"),
        load("cpu-trial")["candidate"],
    )
    names = {
        0: "First version with a million papers",
        2: "Cards read only for the page shown",
        3: "Ranking code warmed at start-up",
        4: "Common files packed into the server code",
        7: "Whole searches run at start-up (\\textbf{deployed})",
    }
    rows = []
    for i, name in names.items():
        c = live[i]["endpoints"]["rank"]
        rows.append([name, str(c["n"])] + [str(c[q]) for q in ("p50", "p90", "p99", "max")])
    c = trial["cpu"][SEARCH[1]]
    rows.append(
        ["Trial with same-day papers (rolled back)", str(c["n"])]
        + [str(c[q]) for q in ("p50", "p90", "p99", "max")]
    )
    c = server["cpu_ms"]
    rows.append(
        ["Whole search on the server, 99k papers", str(c["n"])]
        + [f"{c[q]:.0f}" for q in ("p50", "p90", "p99", "max")]
    )
    table("cpu", "lrrrrr", ["Version", "Measured", "p50", "p90", "p99", "Max"], rows)
    now = live[7]["endpoints"]
    m |= {
        "EmbedMedian": str(now["embed"]["p50"]),
        "EmbedTail": str(now["embed"]["p99"]),
        "RankMedian": str(now["rank"]["p50"]),
        "RankTail": str(now["rank"]["p99"]),
        "TrialSearches": num(trial["searches"]),
        "TrialRankMedian": str(trial["cpu"][SEARCH[1]]["p50"]),
        "DeploySearches": num(live[6]["searches"] + live[7]["searches"]),
    }
    r = load("load-live")
    later, embed, rank = r["later_search_ms"], *(r["server_ms"][p] for p in SEARCH[:2])
    m |= {
        "LoadSearches": num(r["searches"]),
        "LoadFailed": str(r["failed"]),
        "LoadMedian": str(later["p50"]),
        "LoadTail": str(later["p95"]),
        "LoadRankTail": str(rank["p95"]),
        "LoadEmbedTail": str(embed["p95"]),
    }


def signed(x: float) -> str:
    return f"${x:+.3f}$"


def storage_tables(m: dict[str, str]) -> None:
    """The storage experiments of doc 08, section 6."""

    def s(name: str) -> Any:
        return load(f"storage-{name}")

    def effect(r: dict[str, Any]) -> list[str]:
        lo, hi = r["ndcg10_diff_95"]
        return [f"{r['ndcg10']:.3f}", f"{signed(r['ndcg10_diff'])} [{lo:.3f}, {hi:.3f}]"]

    bits, prune = s("quantisation"), s("pruning")["rows"]
    rows = [[f"{r['bits']} bits", f"{r['mb']:.1f} MB", "", *effect(r)] for r in bits["rows"]]
    for r in prune:
        name = (
            "all postings"
            if r["keep"] is None
            else f"above {num(r['threshold'])} keep {num(r['keep'])}"
        )
        rows.append([name, f"{r['mb']:.1f} MB", num(r["postings_per_search"]), *effect(r)])
    table(
        "storage-lexical", "lrrrl", ["Variant", "Postings", "Scored", "nDCG@10", "Difference"], rows
    )

    w = s("early-stop")["rows"]
    data(
        "early-stop",
        [("budget", "ndcg")] + [(r["budget"], r["ndcg10"]) for r in w if r["budget"] is not None],
    )
    table(
        "early-stop",
        "rrrl",
        ["Limit", "Scored", "p99 ms", "nDCG@10"],
        [
            [
                "none" if r["budget"] is None else num(r["budget"]),
                num(r["postings_mean"]),
                f"{r['lexical_ms_p99']:.1f}",
                f"{r['ndcg10']:.3f}",
            ]
            for r in w
            if r["budget"] in (5000, 25000, 50000, 100000, 200000, None)
        ],
    )

    order, blocks = s("order"), s("blocks")["rows"]
    files = load("index-1m-build")["files"]
    base = next(r for r in blocks if r["papers_per_file"] == 512)["files_at_1m"]
    table(
        "blocks",
        "rrrrr",
        ["Papers per file", "Paper page", "Result page", "Files opened", "Index files"],
        [
            [
                num(r["papers_per_file"]),
                f"{r['paper_page_kb']} KB",
                f"{num(r['result_page_kb'])} KB",
                f"{r['result_page_files']:.1f}",
                num(files - base + r["files_at_1m"]),
            ]
            for r in blocks
        ],
    )
    pack = {r["packP99Bytes"] // 1024: r for r in s("packs")["rows"]}
    by = {r["order"]: r["bits_per_posting"] for r in order["postings"]}
    m |= {
        "SixBitSaving": pct(1 - bits["rows"][0]["mb"] / bits["rows"][1]["mb"], 0),
        "PruneWork": pct(1 - prune[2]["postings_per_search"] / prune[0]["postings_per_search"], 0),
        "OrderTopicBits": f"{by['topic']:.1f}",
        "OrderRandomBits": f"{by['random']:.1f}",
        "OrderTopicFiles": f"{order['card_files_per_result_page']['topic']:.1f}",
        "OrderRandomFiles": f"{order['card_files_per_result_page']['random']:.1f}",
        "PackBigKB": num(pack[96]["kb_mean"]),
        "PackSmallKB": num(pack[32]["kb_mean"]),
    }


def plan_table() -> None:
    rows = []
    for name, steps in load("query-plans")["plans"].items():
        for i, step in enumerate(steps):
            rows.append([tex(name) if i == 0 else "", f"\\texttt{{\\small {tex(step)}}}"])
    table("query-plans", "ll", ["Query", "Plan"], rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    macros: dict[str, str] = {}
    index_tables(macros)
    vector_tables(macros)
    quality_tables(macros)
    serving_tables(macros)
    storage_tables(macros)
    plan_table()
    c = load("index-1m-checks")
    macros |= {
        "FourGFirst": f"{c['local_4g_first_s']:.2f}",
        "FourGRepeat": f"{c['local_4g_repeat_s']:.2f}",
        "DailyFound": str(c["daily_check_found"]),
        "DailyTotal": str(c["daily_check_total"]),
        "IndexMinutes": str(c["index_minutes"]),
        "IndexPeakGB": f"{c['index_peak_gb']:.0f}",
        "BuildMinutes": str(c["build_minutes"]),
        "OldCpuMedian": str(c["worker_only_search"]["cpu_p50_ms"]),
        "OldCpuTail": str(c["worker_only_search"]["cpu_p99_ms"]),
        "OldFailed": str(c["worker_only_search"]["failed"]),
        "OldSearches": str(c["worker_only_search"]["searches"]),
        "OldAnnRecall": f"{c['first_ann_layout_recall_100']:.2f}",
        "KappaQwen": f"{c['judge_kappa']['qwen_csfcube']:.2f}",
        "KappaExperts": f"{c['judge_kappa']['experts_csfcube']:.2f}",
        "KappaQwenMean": f"{c['judge_kappa']['qwen_mean']:.3f}",
        "KappaMinMean": f"{c['judge_kappa']['min_mean']:.3f}",
        "KappaLlamaMean": f"{c['judge_kappa']['llama_mean']:.3f}",
        "JudgedPairs": num(c["judged_pairs_sample"]),
        "BoostBefore": pct(c["fixed_boost"]["known_before"]),
        "BoostAfter": pct(c["fixed_boost"]["known_after"]),
        "BoostP": f"{c['fixed_boost']['p']:.2f}",
        "BoostTwoAfter": pct(c["retrained_with_boost"]["known_after"]),
        "BoostTwoLowBefore": pct(c["retrained_with_boost"]["low_before"]),
        "BoostTwoLowAfter": pct(c["retrained_with_boost"]["low_after"]),
    }
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(macros)} numbers written to {OUT}")


if __name__ == "__main__":
    main()
