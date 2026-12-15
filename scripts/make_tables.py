"""Turn benchmark JSONs into the paper's LaTeX tables and figures.

    python scripts/make_tables.py

Reads  results/metrics/bench_dev.json, bench_dev_perquery.json, bench_train.json (optional),
       data_analysis_train.json, pool_selection.json, results/cache/*/dev_1a/plan*.json
Writes paper/tables/*.tex, paper/figures/*.pdf, results/metrics/analysis_dev.json
"""

from __future__ import annotations

import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from chronofuse.bench import load_stage  # noqa: E402
from chronofuse.config import resolve_path  # noqa: E402
from chronofuse.data.reteco import TRACK1_DOMAINS, load_guidance  # noqa: E402

M = resolve_path("results/metrics")
T = resolve_path("paper/tables")
F = resolve_path("paper/figures")
OFFICIAL_DEV = {  # starter_kit/BASELINE_RESULTS.md (v1.1), 1a dev / 1b dev
    "bitcoin": (0.0370, 0.0299),
    "cardano": (0.1027, 0.0627),
    "economics": (0.0467, 0.0463),
    "genealogy": (0.1949, 0.2183),
    "history": (0.0873, 0.1015),
    "hsm": (0.2489, 0.2140),
    "iota": (0.3309, 0.4195),
    "law": (0.0574, 0.0549),
    "monero": (0.0320, 0.0113),
    "politics": (0.2625, 0.2371),
    "quant": (0.0237, 0.0403),
    "travel": (0.0442, 0.0645),
    "workplace": (0.0230, 0.0297),
}
GROUP_TITLES = {
    "lexical": "Lexical",
    "time": "Time matching (ablation, not in the final system)",
    "dense": "Dense and reasoning-trained retrieval",
    "llm": "LLM query expansion",
    "pool": "Train-selected hybrid pool",
    "rerank": r"Rerankers on the BM25 $\oplus$ dense top-100",
    "final": r"Rerankers on the pool's top-100, fused with the pool (final)",
}
GROUP_ORDER = list(GROUP_TITLES)
# Systems reported in the paper's full table: (id, group, label). Other cached systems
# (RAPTOR trees, temporal PRF, year-token weighting, late fusion, ...) are left out.
PAPER_ROWS = [
    ("bm25", "lexical", "BM25, passages + MaxP"),
    ("bm25_full", "lexical", "BM25, 1b input = full question + step"),
    ("rm3", "lexical", "BM25 + RM3"),
    ("prior_exp", "time", "BM25 + year prior (rule-based years)"),
    ("bm25+timefilter", "time", r"BM25 $\oplus$ year-filtered BM25"),
    ("bm25+kg", "time", r"BM25 $\oplus$ temporal knowledge graph"),
    ("meta_tf_bm25", "time", "BM25, LLM-period filter"),
    ("meta_tf_dense", "time", "Dense, LLM-period filter"),
    ("meta_prior", "time", r"BM25 $\oplus$ dense + LLM-period prior"),
    ("dense", "dense", "Dense, Qwen3-Embedding-0.6B (passages)"),
    ("dense_doc", "dense", "Dense, document vectors"),
    ("bm25+dense", "dense", r"BM25 $\oplus$ dense"),
    ("rir", "dense", "ReasonIR-8B (passages)"),
    ("rir_reason", "dense", "ReasonIR-8B + LLM reasoning"),
    ("llm_kw_fb", "llm", "BM25 + LLM keywords (with BM25 feedback)"),
    ("llm_q2d", "llm", "BM25 + LLM pseudo answer (query2doc)"),
    ("llm_q2d_fb", "llm", "query2doc with BM25 feedback"),
    ("llm_multi", "llm", "LLM sub-queries + event chain"),
    ("meta_kw", "llm", "BM25 + small-LLM query metadata"),
    ("meta_field", "llm", "BM25 over small-LLM document metadata"),
    ("nbr_bm25", "llm", "Neighbouring events (BM25)"),
    ("nbr_hybrid", "llm", r"Neighbouring events (BM25 $\oplus$ dense)"),
    ("wiki", "rag", "LLM wiki (pages $\\rightarrow$ cited documents)"),
    ("wiki_graph", "rag", "LLM wiki + [[link]] hop"),
    ("dense+wiki", "rag", r"Dense $\oplus$ LLM wiki"),
    ("graph", "rag", "Graph RAG over LLM entities/events (PPR)"),
    ("graph_nbr", "rag", "Graph RAG, + neighbouring-event seeds"),
    ("agentic", "rag", "Agentic RAG (2 search rounds)"),
    ("rir_reason_q4", "dense", "ReasonIR-8B + Qwen4-35B-A3B reasoning"),
    ("rir_reason_gemma4", "dense", "ReasonIR-8B + Gemma-4-31B reasoning"),
    ("rir_reason_muse", "dense", "ReasonIR-8B + Muse-Glimmer-30B reasoning"),
    ("pool_sel", "pool", "Train-selected pool (weighted RRF)"),
    ("ce_minilm", "rerank", r"$\rightarrow$ MiniLM-L12 (cross-encoder)"),
    ("ce_bge", "rerank", r"$\rightarrow$ BGE-reranker-v2-m3 (cross-encoder)"),
    ("q3rr06", "rerank", r"$\rightarrow$ Qwen3-Reranker-0.6B (cross-decoder)"),
    ("q3rr4", "rerank", r"$\rightarrow$ Qwen3-Reranker-4B (cross-decoder)"),
    ("sel_ce_bge", "final", "BGE-reranker-v2-m3"),
    ("sel_q3rr06", "final", "Qwen3-Reranker-0.6B"),
    ("sel_q3rr4", "final", "Qwen3-Reranker-4B"),
    ("chronofuse", "final", r"\textbf{\sys} (train-selected reranker)"),
]
# TEMPO leaderboard (Abdallah et al., 2026; tempo-bench.github.io), nDCG@10 x100 over all 1,730
# questions (Task 1) and the 3,976 steps in the Query+Step setting (Task 2).
TEMPO_BOARD = [
    ("BM25", 10.8, 10.8),
    ("Contriever", 21.4, 20.7),
    ("BGE", 22.0, 21.5),
    ("Qwen", 22.8, 28.2),
    ("Rader", 24.2, 25.5),
    ("Inst-L", 24.8, 26.9),
    ("SBERT", 24.9, 25.9),
    ("GritLM", 27.2, 28.2),
    ("ReasonIR", 27.2, 35.0),
    ("SFR", 30.0, 33.3),
    ("E5", 30.4, 32.1),
    ("DiVeR", 32.0, 33.3),
    ("ReasonIR + GPT-4o reasoning", 41.0, None),
]


def esc(s: str) -> str:
    return (
        s.replace("⊕", r"$\oplus$")
        .replace("→", r"$\rightarrow$")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("x0.5", r"$\times$0.5")
    )


def fmt(v, p=None, best=False):
    if v is None:
        return "--"
    s = f"{v:.3f}".lstrip("0") if v < 1 else f"{v:.3f}"
    if p is not None and p < 0.05:
        s += r"$^{\dagger}$"
    return rf"\textbf{{{s}}}" if best else s


def full_table(dev: dict) -> str:
    a, b = dev["1a"], dev["1b"]
    rows_def = [(k, g, lab) for k, g, lab in PAPER_ROWS if k in a or k in b]
    ids = [k for k, _, _ in rows_def]
    meta = {k: (g, lab) for k, g, lab in rows_def}
    best_a = max(a[k]["macro"] for k in ids if k in a)
    best_b = max(b[k]["macro"] for k in ids if k in b)
    rows = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{\textbf{1a (whole query)}} & "
        r"\multicolumn{2}{c}{\textbf{1b (step-wise)}} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"& \textbf{System} & nDCG@10 & R@100 & nDCG@10 & R@100 \\",
        r"\midrule",
        rf"& BM25, document level (official baseline) & {fmt(a['official_bm25'])} & -- & "
        rf"{fmt(b['official_bm25'])} & -- \\",
    ]
    group = None
    for k in ids:
        ra, rb = a.get(k), b.get(k)
        if meta[k][0] != group:
            group = meta[k][0]
            rows.append(r"\midrule")
            rows.append(
                rf"\multicolumn{{6}}{{l}}{{\textit{{{GROUP_TITLES.get(group, group)}}}}} \\"
            )
        extra = ""
        if ra and "lam" in ra:
            extra = rf" ($\lambda{{=}}{ra['lam']}$)"
        if ra and "stage" in ra:
            extra = rf" ($\alpha{{=}}0.{ra['stage'][-1]}$)"
        cells = []
        for r, best in ((ra, best_a), (rb, best_b)):
            if r is None:
                cells += ["--", "--"]
            else:
                cells += [
                    fmt(r["macro"], r.get("p_vs_bm25"), r["macro"] == best),
                    fmt(r["recall100"]),
                ]
        rows.append(rf"& {meta[k][1]}{extra} & " + " & ".join(cells) + r" \\")
    rows += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Macro nDCG@10 and recall@100 on the RETECO Track~1 \textbf{dev} split "
        r"(13 domains, v1.1). Hyper-parameters, the pool composition and the reranker were "
        r"selected on \textbf{train}. $^{\dagger}$: different from our passage BM25 at "
        r"$p<0.05$ (paired randomisation test over queries/steps). $\oplus$: reciprocal rank "
        r"fusion. --: not run (the 4B reranker on 1b, see \S\ref{sec:setup}).}",
        r"\label{tab:full}",
        r"\end{table*}",
    ]
    return "\n".join(rows)


def main_table(dev: dict, train: dict | None) -> str:
    keys = [
        ("bm25", "BM25 passages + MaxP"),
        ("dense", "Dense (Qwen3-Emb.-0.6B)"),
        ("rir", "ReasonIR-8B"),
        ("agentic", "Agentic RAG (Qwen3-8B)"),
        ("pool_sel", "Hybrid pool (train-selected)"),
        ("chronofuse", r"\sys (final)"),
    ]
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{1a}} & \multicolumn{2}{c}{\textbf{1b}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"\textbf{System} & train & dev & train & dev \\",
        r"\midrule",
        r"BM25 (official) & .108 & .115 & .102 & .118 \\",
    ]
    for k, lab in keys:
        cells = []
        for sub in ("1a", "1b"):
            for src in (train, dev):
                r = (src or {}).get(sub, {}).get(k)
                cells.append(fmt(r["macro"]) if r else "--")
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    rows += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Macro nDCG@10 on RETECO Track~1 (v1.1). Final variants are chosen on train; "
        r"for 1a it reranks the pool without agentic RAG (Section~\ref{sec:results}).}",
        r"\label{tab:main}",
        r"\end{table}",
    ]
    return "\n".join(rows)


RR_PRETTY = {
    "ce_minilm": "MiniLM-L12",
    "ce_bge": "BGE-reranker-v2-m3",
    "q3rr06": "Qwen3-Reranker-0.6B",
    "q3rr4": "Qwen3-Reranker-4B",
}
RR_NAMES = [
    ("ce_minilm", "MiniLM-L12 (33M)", "enc."),
    ("ce_bge", "BGE-v2-m3 (568M)", "enc."),
    ("q3rr06", "Qwen3-Rerank. 0.6B", "dec."),
    ("q3rr4", "Qwen3-Rerank. 4B", "dec."),
]


def rerank_table(dev: dict, train: dict | None) -> str:
    """Cross-encoders vs cross-decoders on the same BM25 ⊕ dense top-100."""
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{\textbf{1a dev}} & \multicolumn{2}{c}{\textbf{1b dev}} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"\textbf{Reranker} & & pure & $\oplus$pool & pure & $\oplus$pool \\",
        r"\midrule",
    ]
    a, b = dev["1a"], dev["1b"]
    pool_a = (a.get("bm25+dense") or {}).get("macro")
    pool_b = (b.get("bm25+dense") or {}).get("macro")
    rows.append(
        rf"none (BM25 $\oplus$ dense) & & \multicolumn{{2}}{{c}}{{{fmt(pool_a)}}} & "
        rf"\multicolumn{{2}}{{c}}{{{fmt(pool_b)}}} \\"
    )
    for k, lab, kind in RR_NAMES:
        cells = []
        for r in (a, b):
            for key in (k, f"{k}+pool"):
                v = r.get(key)
                cells.append(fmt(v["macro"], v.get("p_vs_bm25")) if v else "--")
        rows.append(f"{lab} & {kind} & " + " & ".join(cells) + r" \\")
    rows += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Pointwise reranking of the same top-100 (BM25 $\oplus$ dense, RRF): "
        r"encoder cross-encoders vs.\ decoder LLM rerankers (``cross-decoders''). "
        r"\emph{pure}: sorted by the reranker; $\oplus$\emph{pool}: RRF of reranker and "
        r"pool ranks. Macro nDCG@10, dev.}",
        r"\label{tab:rerank}",
        r"\end{table}",
    ]
    return "\n".join(rows)


RAG_ROWS = [
    ("dense", "Classic vector RAG (Qwen3-Embedding)"),
    ("meta_field", "Metadata-enriched (LLM entities, events)"),
    ("graph", "Graph RAG (entity graph, PPR)"),
    ("graph_nbr", r"\quad + neighbouring-event seeds"),
    ("wiki", "LLM wiki (Obsidian pages)"),
    ("wiki_graph", r"\quad + one [[link]] hop"),
    ("dense+wiki", r"Vector RAG $\oplus$ LLM wiki"),
    ("agentic", "Agentic RAG (2 rounds, Qwen3-8B)"),
    ("rir", "ReasonIR-8B"),
    ("rir_reason", r"\quad + Qwen3-8B reasoning"),
    ("rir_reason_q4", r"\quad + Qwen4-35B-A3B reasoning"),
    ("rir_reason_gemma4", r"\quad + Gemma-4-31B reasoning"),
    ("rir_reason_muse", r"\quad + Muse-Glimmer-30B reasoning"),
]


def rag_table(dev: dict) -> str:
    """RAG paradigms and reasoning generators over the same corpus (dev)."""
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\textbf{Channel} & \textbf{1a} & \textbf{1b} & \textbf{R@100 1a} \\",
        r"\midrule",
    ]
    a, b = dev["1a"], dev["1b"]
    for sid, lab in RAG_ROWS:
        ra, rb = a.get(sid), b.get(sid)
        if not ra and not rb:
            continue
        if sid == "rir":
            rows.append(r"\midrule")
        cells = [
            fmt(ra["macro"], ra.get("p_vs_bm25")) if ra else "--",
            fmt(rb["macro"], rb.get("p_vs_bm25")) if rb else "--",
            fmt(ra["recall100"]) if ra else "--",
        ]
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    rows += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{RAG paradigms on the same corpus and candidate depth (top-100), with "
        r"ReasonIR for reference. Macro nDCG@10, dev; "
        r"$^{\dagger}$: different from passage BM25 at $p<0.05$.}",
        r"\label{tab:rag}",
        r"\end{table}",
    ]
    return "\n".join(rows)


def per_domain_fig(dev: dict) -> None:
    a = dev["1a"]
    final = a.get("chronofuse") or a.get("pool_sel") or a.get("dense")
    x = np.arange(len(TRACK1_DOMAINS))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.bar(
        x - w,
        [OFFICIAL_DEV[d][0] for d in TRACK1_DOMAINS],
        w,
        label="BM25 (official)",
        color="#bbbbbb",
    )
    ax.bar(
        x,
        [a["bm25"]["per_domain"][d] for d in TRACK1_DOMAINS],
        w,
        label="BM25 passages+MaxP",
        color="#6699cc",
    )
    ax.bar(
        x + w,
        [final["per_domain"][d] for d in TRACK1_DOMAINS],
        w,
        label="ChronoFuse",
        color="#cc5533",
    )
    ax.set_xticks(x, TRACK1_DOMAINS, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("nDCG@10 (1a dev)", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(F / "per_domain.pdf")
    plt.close(fig)


def intent_analysis(perq: dict) -> dict:
    """nDCG@10 by gold temporal intent (dev guidance used for analysis only)."""
    root = resolve_path("data/raw/reteco")
    intent = {}
    for d in TRACK1_DOMAINS:
        for qid, g in load_guidance(root, d, "dev").items():
            intent[f"{d}/{qid}"] = g.get("query_guidance", {}).get("temporal_intent", "none")
    out: dict = {}
    for sid in ("bm25", "dense", "pool_sel", "chronofuse"):
        scores = perq["1a"].get(sid)
        if not scores:
            continue
        by = defaultdict(list)
        for k, v in scores.items():
            by[intent.get(k, "none")].append(v)
        out[sid] = {i: (round(float(np.mean(v)), 4), len(v)) for i, v in by.items()}
    return out


def intent_fig(ia: dict) -> None:
    if "bm25" not in ia:
        return
    short = {
        "event_verification_and_authenticity": "event verification",
        "period_definition": "period definition",
        "ongoing_status": "ongoing status",
    }
    top = [i for i, (_, n) in sorted(ia["bm25"].items(), key=lambda kv: -kv[1][1]) if n >= 15]
    systems = [
        (s, lab, c)
        for s, lab, c in (
            ("bm25", "BM25", "#6699cc"),
            ("dense", "Dense", "#88aa55"),
            ("chronofuse", "ChronoFuse", "#cc5533"),
        )
        if s in ia
    ]
    y = np.arange(len(top))
    h = 0.8 / len(systems)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for j, (s, lab, c) in enumerate(systems):
        ax.barh(
            y + (j - (len(systems) - 1) / 2) * h, [ia[s][i][0] for i in top], h, label=lab, color=c
        )
    ax.set_yticks(
        y, [f"{short.get(i, i).replace('_', ' ')} ({ia['bm25'][i][1]})" for i in top], fontsize=6.5
    )
    ax.invert_yaxis()
    ax.set_xlabel("nDCG@10 (1a dev)", fontsize=7)
    ax.tick_params(axis="x", labelsize=6)
    ax.legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(F / "intent.pdf")
    plt.close(fig)


def planner_accuracy() -> dict:
    """Agreement of the LLM plan with the gold dev guidance (analysis only)."""
    root = resolve_path("data/raw/reteco")
    agree = n = win_hit = win_n = 0
    n_events = []
    for d in TRACK1_DOMAINS:
        plans = load_stage(d, "dev", "1a", "plan") or {}
        guid = load_guidance(root, d, "dev")
        for qid, p in plans.items():
            g = guid.get(qid, {}).get("query_guidance", {})
            if not g:
                continue
            n += 1
            agree += p.get("temporal_intent") == g.get("temporal_intent")
            n_events.append(len(p.get("events", [])))
            import re

            years = {
                int(y)
                for a in g.get("key_time_anchors", [])
                for y in re.findall(r"\b(1[0-9]{3}|20[0-3][0-9])\b", str(a))
            }
            if years:
                win_n += 1
                w = p.get("year_window")
                win_hit += bool(w and any(w[0] - 1 <= y <= w[1] + 1 for y in years))
    return {
        "queries": n,
        "intent_acc": round(agree / max(1, n), 3),
        "window_hit_when_gold_has_year": round(win_hit / max(1, win_n), 3),
        "gold_with_year": win_n,
        "avg_events": round(float(np.mean(n_events or [0])), 2),
    }


def data_table() -> str:
    a = json.loads((M / "data_analysis_train.json").read_text())["summary"]
    pct = lambda k: f"{100 * a[k]:.1f}\\%"  # noqa: E731
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lr}",
        r"\toprule",
        rf"Train queries & {a['queries']} \\",
        rf"\quad with an explicit year (rule extractor) & {pct('pct_queries_explicit_year')} \\",
        rf"\quad with a relative time expression & {pct('pct_queries_relative_expr')} \\",
        rf"\quad marked temporal in the guidance & {pct('pct_queries_guidance_temporal')} \\",
        rf"Gold documents per query & {a['gold_per_query']:.2f} \\",
        r"\midrule",
        rf"Corpus documents with $\geq$1 year & {pct('pct_docs_with_year')} \\",
        rf"Gold documents with $\geq$1 year & {pct('pct_gold_with_year')} \\",
        rf"BM25 top-10 non-gold with $\geq$1 year & {pct('pct_bm25top10_nongold_with_year')} \\",
        r"\midrule",
        r"\multicolumn{2}{l}{\textit{Queries with an explicit year:}} \\",
        rf"\quad gold docs overlapping a query year & {pct('pct_gold_overlap_query_years')} \\",
        rf"\quad BM25 top-10 non-gold overlapping & "
        rf"{pct('pct_bm25top10_nongold_overlap_query_years')} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Temporal statistics of RETECO Track~1 (train). Gold evidence carries "
        r"\emph{fewer} explicit years, and overlaps the query's years \emph{less} often, than "
        r"the non-relevant documents BM25 ranks highly.}",
        r"\label{tab:data}",
        r"\end{table}",
    ]
    return "\n".join(rows)


def numbers_tex(dev: dict, train: dict | None, sel: dict, analysis: dict) -> str:
    """LaTeX macros for every number quoted in the text (regenerated with the tables)."""

    def g(sub, key, field="macro", src=dev):
        r = (src or {}).get(sub, {}).get(key)
        return r.get(field) if isinstance(r, dict) else None

    def f3(v):
        return "--" if v is None else f"{v:.3f}".lstrip("0")

    names = {
        "bm25": "Bm",
        "dense": "Dense",
        "dense_doc": "DenseDoc",
        "raptor": "Raptor",
        "raptor_t": "RaptorT",
        "bm25+dense": "BmDense",
        "pool_sel": "Pool",
        "rm3": "Rm",
        "prior_exp": "PriorExp",
        "prior_tprf": "PriorTprf",
        "bm25+timefilter": "BmTime",
        "bm25+kg": "BmKg",
        "kg": "Kg",
        "llm_q2d": "Qtd",
        "llm_q2d_fb": "QtdFb",
        "llm_multi": "Multi",
        "llm_multi_fb": "MultiFb",
        "llm_kw": "Kw",
        "llm_kw_fb": "KwFb",
        "ce_minilm": "MiniLM",
        "ce_minilm+pool": "MiniLMPool",
        "ce_bge": "Bge",
        "ce_bge+pool": "BgePool",
        "q3rr06": "QsmallRR",
        "q3rr06+pool": "QsmallRRPool",
        "q3rr4": "QbigRR",
        "q3rr4+pool": "QbigRRPool",
        "listwise": "Listwise",
        "chronofuse": "Final",
        "bm25_y05": "BmYhalf",
        "bm25_y0": "BmYzero",
        "late_ce_minilm": "LateMiniLM",
        "late_ce_bge": "LateBge",
        "late_q3rr06": "LateQsmall",
        "late_q3rr4": "LateQbig",
        "sel_ce_bge": "SelBge",
        "sel_q3rr06": "SelQsmall",
        "sel_q3rr4": "SelQbig",
        "meta_kw": "MetaKw",
        "meta_field": "MetaField",
        "meta_tf_bm25": "MetaTfBm",
        "meta_tf_dense": "MetaTfDense",
        "meta_prior": "MetaPrior",
        "meta_hybrid": "MetaHybrid",
        "nbr_bm25": "NbrBm",
        "nbr_hybrid": "NbrHybrid",
        "rir": "Rir",
        "rir_reason": "RirReason",
        "rir+rir_reason": "RirBoth",
        "wiki": "Wiki",
        "wiki_graph": "WikiGraph",
        "dense+wiki": "DenseWiki",
        "graph": "Graph",
        "graph_nbr": "GraphNbr",
        "agentic": "Agentic",
        "rir_reason_q4": "RirReasonQfour",
        "rir_reason_gemma4": "RirReasonGemma",
        "rir_reason_muse": "RirReasonMuse",
    }

    pretty = {
        "dense": "dense",
        "dense_doc": "dense document vectors",
        "bm25": "BM25",
        "llm_q2d_fb": "query2doc with BM25 feedback",
        "llm_q2d": "query2doc",
        "llm_multi": "LLM sub-queries",
        "llm_multi_fb": "LLM sub-queries with BM25 feedback",
        "llm_kw": "LLM keywords",
        "llm_kw_fb": "LLM keywords with BM25 feedback",
        "raptor_t": "temporal RAPTOR",
        "raptor": "RAPTOR",
        "kg": "temporal KG",
        "rm3_a03": "RM3",
        "timefilter": "year-filtered BM25",
        "nbr_hybrid": "neighbouring events",
        "nbr_bm25": "neighbouring events (BM25)",
        "rir": "ReasonIR",
        "rir_reason": "ReasonIR with LLM reasoning",
        "meta_field": "metadata index",
        "meta_kw": "metadata keywords",
        "meta_tf_dense": "period-filtered dense",
        "meta_tf_bm25": "period-filtered BM25",
        "agentic": "agentic RAG",
        "wiki": "LLM wiki",
        "wiki_graph": "LLM wiki with link hop",
        "graph": "graph RAG",
        "graph_nbr": "graph RAG with neighbouring events",
    }

    def chan(c: str, w: float) -> str:
        c = pretty.get(c, c.replace("_", "\\_"))
        return c if w == 1 else c + " ($\\times$" + str(w) + ")"

    m = {}
    for sub in ("1a", "1b"):
        S = sub[1].upper()
        off = dev[sub]["official_bm25"]
        for key, nm in names.items():
            m[f"r{nm}{S}"] = f3(g(sub, key))
        fin = g(sub, "chronofuse")
        m[f"rOfficial{S}"] = f3(off)
        m[f"gainOfficial{S}"] = m[f"gainBm{S}"] = "--"
        if fin:
            m[f"gainOfficial{S}"] = f"{100 * (fin / off - 1):.0f}"
            m[f"gainBm{S}"] = f"{100 * (fin / g(sub, 'bm25') - 1):.0f}"
        m[f"rRecallFinal{S}"] = f3(g(sub, "chronofuse", "recall100"))
        m[f"rRecallBm{S}"] = f3(g(sub, "bm25", "recall100"))
        m[f"rRecallPool{S}"] = f3(g(sub, "pool_sel", "recall100"))
        for key, nm in (
            ("dense", "Dense"),
            ("wiki", "Wiki"),
            ("wiki_graph", "WikiGraph"),
            ("graph", "Graph"),
            ("agentic", "Agentic"),
            ("meta_field", "MetaField"),
        ):
            m[f"rRecall{nm}{S}"] = f3(g(sub, key, "recall100"))
        m[f"rTrainFinal{S}"] = f3(g(sub, "chronofuse", src=train))
        ch = sel.get(sub, {}).get("weights", {})
        m[f"poolChannels{S}"] = ", ".join(chan(c, w) for c, w in ch.items())
        rr = (dev[sub].get("chronofuse") or {}).get("reranker") or "--"
        base_rr = rr.split("_", 1)[1] if rr.startswith(("sel_", "late_")) else rr
        m[f"finalRerank{S}"] = RR_PRETTY.get(base_rr, base_rr)
        lam = (dev[sub].get("meta_prior") or {}).get("lam")
        m[f"metaPriorLam{S}"] = "--" if lam is None else str(lam)
        pd = (dev[sub].get("chronofuse") or {}).get("p_vs_dense")
        m[f"pFinalDense{S}"] = (
            "--" if pd is None else (r"$<$\,0.001" if pd < 0.001 else rf"$=$\,{pd:.3f}")
        )
    a = json.loads((M / "data_analysis_train.json").read_text())["summary"]
    m["pctdocyear"] = f"{100 * a['pct_docs_with_year']:.0f}\\%"
    m["pctGoldOverlap"] = f"{100 * a['pct_gold_overlap_query_years']:.0f}\\%"
    m["pctTopOverlap"] = f"{100 * a['pct_bm25top10_nongold_overlap_query_years']:.0f}\\%"
    pl = analysis.get("planner", {})
    m["plannerIntentAcc"] = f"{100 * pl.get('intent_acc', 0):.0f}\\%"
    m["plannerWindowHit"] = f"{100 * pl.get('window_hit_when_gold_has_year', 0):.0f}\\%"
    m["plannerEvents"] = f"{pl.get('avg_events', 0):.1f}"
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    return "% generated by scripts/make_tables.py\n" + "\n".join(lines) + "\n"


DOMAIN_ORDER = TRACK1_DOMAINS


def pooled(perq_train: dict, perq_dev: dict, sub: str, sid: str) -> float | None:
    """Macro nDCG@10 over train + dev together (TEMPO evaluates all 1,730 questions)."""
    a, b = perq_train.get(sub, {}).get(sid), perq_dev.get(sub, {}).get(sid)
    if not a or not b:
        return None
    allq = {**a, **b}
    by = defaultdict(list)
    for k, v in allq.items():
        by[k.split("/", 1)[0]].append(v)
    return float(np.mean([np.mean(v) for v in by.values()]))


def tempo_table(rows_ours: list[tuple[str, float | None, float | None]]) -> str:
    """Our systems next to the TEMPO leaderboard (same questions and steps)."""
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\textbf{System} & \textbf{1a} & \textbf{1b} \\",
        r"\midrule",
        r"\multicolumn{3}{l}{\textit{TEMPO leaderboard \citep{abdallah2026tempo}}} \\",
    ]
    best_a = max(v for _, v, _ in TEMPO_BOARD[:-1])
    best_b = max(v for _, _, v in TEMPO_BOARD if v is not None)
    for name, va, vb in TEMPO_BOARD:
        ca = "--" if va is None else (rf"\underline{{{va:.1f}}}" if va == best_a else f"{va:.1f}")
        cb = "--" if vb is None else (rf"\underline{{{vb:.1f}}}" if vb == best_b else f"{vb:.1f}")
        rows.append(f"{esc(name)} & {ca} & {cb} \\\\")
    rows += [r"\midrule", r"\multicolumn{3}{l}{\textit{Ours (RETECO v1.1)}} \\"]
    for name, va, vb in rows_ours:
        f = lambda v: "--" if v is None else f"{100 * v:.1f}"  # noqa: E731
        rows.append(f"{name} & {f(va)} & {f(vb)} \\\\")
    rows += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{nDCG@10 ($\times$100) on all 1{,}730 TEMPO questions (1a) and 3{,}976 steps "
        r"(1b, \emph{Query+Step} on the leaderboard), i.e.\ RETECO train $+$ dev. Leaderboard "
        r"numbers are copied from \citet{abdallah2026tempo}; underlined: best single retriever. "
        r"Caveats: our runs use the deduplicated RETECO~v1.1 corpora (1.17M documents vs.\ "
        r"1.65M), and the train part of our numbers was used for selection.}",
        r"\label{tab:tempo}",
        r"\end{table}",
    ]
    return "\n".join(rows)


def exact_macros(bench: dict, perq: dict) -> None:
    """Replace the 4-decimal macro scores by exact values from the per-query scores, so that
    3-decimal table entries are rounded once (no double rounding)."""
    for sub, systems in perq.items():
        for sid, scores in systems.items():
            by = defaultdict(list)
            for k, v in scores.items():
                by[k.split("/", 1)[0]].append(v)
            if sid in bench.get(sub, {}) and by:
                bench[sub][sid]["macro"] = float(np.mean([np.mean(v) for v in by.values()]))


def merge_rounds(dev: dict, train: dict | None, perq: dict, trq: dict) -> dict:
    """The final system is chosen on train per sub-track among the complete final variants of
    both rounds: v2 (pool without agentic RAG; 4B reranker on that pool's top-100) and the
    current one (pool with agentic RAG). Overwrites ``chronofuse`` in place; returns the round
    chosen per sub-track."""
    out = {}
    p_dev, p_tr = M / "bench_dev_v2.json", M / "bench_train_v2.json"
    if not (train and p_dev.exists() and p_tr.exists()):
        return out
    d2, t2 = json.loads(p_dev.read_text()), json.loads(p_tr.read_text())
    pd2 = json.loads((M / "bench_dev_perquery_v2.json").read_text())
    pt2 = json.loads((M / "bench_train_perquery_v2.json").read_text())
    for sub in ("1a", "1b"):
        cur, old = train[sub].get("chronofuse"), t2[sub].get("chronofuse")
        out[sub] = "v3"
        if cur and old and old["macro"] > cur["macro"]:
            out[sub] = "v2"
            dev[sub]["chronofuse"] = {**d2[sub]["chronofuse"], "round": "v2"}
            train[sub]["chronofuse"] = {**old, "round": "v2"}
            perq[sub]["chronofuse"] = pd2[sub]["chronofuse"]
            trq[sub]["chronofuse"] = pt2[sub]["chronofuse"]
    return out


def main() -> None:
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    dev = json.loads((M / "bench_dev.json").read_text())
    trp = M / "bench_train.json"
    train = json.loads(trp.read_text()) if trp.exists() else None
    perq = json.loads((M / "bench_dev_perquery.json").read_text())
    trq = M / "bench_train_perquery.json"
    trq_cur = json.loads(trq.read_text()) if trq.exists() else {}
    rounds = merge_rounds(dev, train, perq, trq_cur)
    exact_macros(dev, perq)
    if train and trq_cur:
        exact_macros(train, trq_cur)
    (T / "full.tex").write_text(full_table(dev))
    (T / "main.tex").write_text(main_table(dev, train))
    (T / "rerank.tex").write_text(rerank_table(dev, train))
    (T / "rag.tex").write_text(rag_table(dev))
    (T / "data.tex").write_text(data_table())
    per_domain_fig(dev)
    ia = intent_analysis(perq)
    intent_fig(ia)
    out = {"intent": ia, "planner": planner_accuracy(), "final_round": rounds}
    (M / "analysis_dev.json").write_text(json.dumps(out, indent=1))
    selp = M / "pool_selection.json"
    sel = json.loads(selp.read_text()) if selp.exists() else {}
    nums = numbers_tex(dev, train, sel, out)
    # v1 (before metadata / neighbouring events / ReasonIR) and the pooled TEMPO-style scores
    from chronofuse.systems import randomization_test

    v1 = json.loads((M / "bench_dev_v1.json").read_text())
    extra = {}
    trq_v2 = trq_cur  # current train per-query scores (final system merged across rounds)
    pq1 = {}
    for name in ("bench_dev_perquery_v1.json", "bench_train_perquery_v1.json"):
        if (M / name).exists():
            pq1[name] = json.loads((M / name).read_text())
    for sub in ("1a", "1b"):
        S = sub[1].upper()
        for key, nm in (("chronofuse", "FinalVone"), ("pool_sel", "PoolVone")):
            r = v1[sub].get(key)
            extra[f"r{nm}{S}"] = "--" if not r else f"{r['macro']:.3f}".lstrip("0")
        d1 = pq1.get("bench_dev_perquery_v1.json", {}).get(sub, {}).get("chronofuse")
        d2 = perq.get(sub, {}).get("chronofuse")
        if d1 and d2:
            pv = randomization_test(d2, d1)
            extra[f"pFinalVone{S}"] = r"$<$\,0.001" if pv < 0.001 else rf"$=$\,{pv:.3f}"
        for sid, nm in (
            ("bm25", "Bm"),
            ("dense", "Dense"),
            ("rir", "Rir"),
            ("rir_reason", "RirReason"),
            ("pool_sel", "Pool"),
            ("chronofuse", "Final"),
        ):
            v = pooled(trq_v2, perq, sub, sid)
            extra[f"pooled{nm}{S}"] = "--" if v is None else f"{100 * v:.1f}"
        t1 = pq1.get("bench_train_perquery_v1.json", {})
        dv1 = pq1.get("bench_dev_perquery_v1.json", {})
        v = pooled(t1, dv1, sub, "chronofuse") if t1 and dv1 else None
        extra[f"pooledFinalVone{S}"] = "--" if v is None else f"{100 * v:.1f}"
    v2p = M / "bench_dev_v2.json"
    if v2p.exists():
        v2 = json.loads(v2p.read_text())
        for sub in ("1a", "1b"):
            for key, nm in (("pool_sel", "PoolVtwo"), ("chronofuse", "FinalVtwo")):
                r = v2[sub].get(key)
                extra[f"r{nm}{sub[1].upper()}"] = "--" if not r else f"{r['macro']:.3f}".lstrip("0")
    wc = M / "wiki_coverage.json"
    if wc.exists():
        w = json.loads(wc.read_text())
        extra["wikiGoldCited"] = f"{100 * w['gold_cited_frac']:.0f}\\%"
        extra["wikiPages"] = f"{w['pages'] / 1000:.1f}k"
    nums += "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(extra.items())) + "\n"
    (T / "numbers.tex").write_text(nums)
    ours = []
    for sid, lab in (
        ("bm25", "BM25, passages + MaxP"),
        ("dense", "Dense (Qwen3-Emb.-0.6B)"),
        ("rir", "ReasonIR-8B, passages"),
        ("rir_reason", "ReasonIR-8B + Qwen3-8B reasoning"),
        ("pool_sel", "Hybrid pool"),
    ):
        ours.append((lab, pooled(trq_v2, perq, "1a", sid), pooled(trq_v2, perq, "1b", sid)))
    ours.append(
        (
            r"\textbf{\sys (final)}",
            pooled(trq_v2, perq, "1a", "chronofuse"),
            pooled(trq_v2, perq, "1b", "chronofuse"),
        )
    )
    (T / "tempo.tex").write_text(tempo_table(ours))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
