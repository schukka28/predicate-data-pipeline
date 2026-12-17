"""Figures 2 and 3 of the final report, from result files committed in the repository.

  python docs/paper/final/figures/make_figures.py        (needs pandas, matplotlib)

Inputs (all under fdasearch/):
  results_v2/metrics.csv                                    zero-shot baselines of the milestone (test, with CIs)
  emb_designs/analysis/results/run_20261205-174958_metrics.csv   first training run (SPLADE/nomic zero-shot and fine-tuned)
  emb_designs/analysis/results/run_20261207-170325_metrics.csv   F2LLM run (F2LLM zero-shot)
  emb_designs/analysis/results/paper/systems.csv            TF-IDF, fine-tuned models, product-code browsing (recomputed on CPU)
  emb_designs/analysis/results/combos.csv                   RRF subsets and the tuned three-member fusion
  emb_designs/analysis/results/paper/final_fusion.json      the final four-member fusion (dev choice, test once)
  emb_designs/analysis/results/paper/by_panel.csv           test primary Hit@10 per review panel and system
Outputs: models_bar.pdf (Figure 2), by_panel.pdf (Figure 3), next to this script.
Colours: the validated categorical palette also used in Figure 1 (blue #257de0, orange #f47230) and its sequential blue
ramp; untuned baselines in neutral gray. Orange is below 3:1 on white, so every bar carries a value label.
"""
import json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
FD = os.path.join(REPO, "fdasearch")
RES = os.path.join(FD, "emb_designs", "analysis", "results")

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a9a9a9"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # sequential blue 100..700

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 7, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": INK2,
                     "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0, "pdf.fonttype": 42})


def ci(df, method, split="test"):
    r = df[(df.method == method) & (df.split == split)].iloc[0]
    return 100 * r.prim_hit10, 100 * r.prim_hit10_lo, 100 * r.prim_hit10_hi


def load_systems():
    v2 = pd.read_csv(os.path.join(FD, "results_v2", "metrics.csv"))
    r1 = pd.read_csv(os.path.join(RES, "run_20261205-174958_metrics.csv"))
    r3 = pd.read_csv(os.path.join(RES, "run_20261207-170325_metrics.csv"))
    sy = pd.read_csv(os.path.join(RES, "paper", "systems.csv"))
    co = pd.read_csv(os.path.join(RES, "combos.csv")).drop(columns="method").rename(columns={"combo": "method"})
    fin = json.load(open(os.path.join(RES, "paper", "final_fusion.json")))["test"]["final4"]
    tuned3 = "tfidf+f2llm+splade (tuned: k10, tfidf 1.1, f2llm 1, splade 0.6)"
    rows = [  # (group, label, (value, lo, hi), colour, ours)
        ("Fusion", "TF-IDF+F2LLM+SPLADE+Gemma, tuned", tuple(100 * fin[c] for c in ("prim_hit10", "prim_hit10_lo", "prim_hit10_hi")), ORANGE, True),
        ("Fusion", "TF-IDF+F2LLM+SPLADE, tuned", ci(co, tuned3), ORANGE, True),
        ("Fusion", "TF-IDF+F2LLM+SPLADE, RRF", ci(co, "tfidf+f2llm+splade"), ORANGE, True),
        ("Fusion", "TF-IDF+F2LLM, RRF", ci(co, "tfidf+f2llm"), ORANGE, True),
        ("Fusion", "TF-IDF+Gemini, RRF (milestone)", ci(v2, "rrf:tfidf|gemini_gemini-embedding-001"), GRAY, False),
        ("Fine-tuned", "EmbeddingGemma-300M", ci(sy, "gemma"), BLUE, True),
        ("Fine-tuned", "F2LLM-v2-0.6B", ci(sy, "f2llm"), BLUE, True),
        ("Fine-tuned", "SPLADE-v2-distill", ci(sy, "splade"), BLUE, True),
        ("Fine-tuned", "nomic-embed + late interaction", ci(r1, "li:models/nomic-li-ft"), BLUE, True),
        ("Fine-tuned", "bge-base-en-v1.5", ci(sy, "bge"), BLUE, True),
        ("Untuned lexical", "TF-IDF", ci(sy, "tfidf"), GRAY, False),
        ("Untuned lexical", "BM25", ci(v2, "bm25"), GRAY, False),
        ("Untuned lexical", "LSA", ci(v2, "lsa"), GRAY, False),
        ("Untuned dense / sparse", "Gemini embedding-001", ci(v2, "gemini:gemini-embedding-001"), GRAY, False),
        ("Untuned dense / sparse", "SPLADE-v2-distill", ci(r1, "splade:opensearch-project/opensearch-neural-sparse-encoding-v2-distill"), GRAY, False),
        ("Untuned dense / sparse", "EmbeddingGemma-300M", ci(v2, "ollama:embeddinggemma"), GRAY, False),
        ("Untuned dense / sparse", "bge-m3", ci(v2, "emb:BAAI/bge-m3"), GRAY, False),
        ("Untuned dense / sparse", "bge-base-en-v1.5", ci(v2, "emb:BAAI/bge-base-en-v1.5"), GRAY, False),
        ("Untuned dense / sparse", "e5-base-v2", ci(v2, "emb:intfloat/e5-base-v2"), GRAY, False),
        ("Untuned dense / sparse", "Qwen3-Embedding-0.6B", ci(v2, "emb:Qwen/Qwen3-Embedding-0.6B"), GRAY, False),
        ("Untuned dense / sparse", "nomic-embed-text", ci(v2, "ollama:nomic-embed-text"), GRAY, False),
        ("Untuned dense / sparse", "F2LLM-v2-0.6B", ci(r3, "emb:codefuse-ai/F2LLM-v2-0.6B"), GRAY, False),
        ("Untuned dense / sparse", "gte-modernbert-base", ci(v2, "emb:Alibaba-NLP/gte-modernbert-base"), GRAY, False),
        ("Untuned dense / sparse", "Qwen3-Embedding-4B", ci(v2, "emb:Qwen/Qwen3-Embedding-4B"), GRAY, False),
        ("Untuned dense / sparse", "all-MiniLM-L6-v2", ci(v2, "emb:sentence-transformers/all-MiniLM-L6-v2"), GRAY, False),
        ("Manual workflow", "Product code, newest first", ci(sy, "pc_recency"), GRAY, False),
    ]
    return rows


def models_bar():
    rows = load_systems()
    groups = list(dict.fromkeys(g for g, *_ in rows))
    y, ys, gy, pos = 0.0, [], {}, []
    for g in groups:
        gy[g] = y; y += 0.75                       # group header line
        for r in rows:
            if r[0] == g:
                pos.append((y, r)); y += 1.0
        y += 0.35
    fig, ax = plt.subplots(figsize=(5.4, 2.85))   # NeurIPS text width 5.5 in
    for yy, (g, lab, (v, lo, hi), col, ours) in pos:
        ax.barh(yy, v, height=0.72, color=col, linewidth=0)
        ax.plot([lo, hi], [yy, yy], color=INK, lw=0.6, solid_capstyle="butt")
        ax.text(hi + 0.6, yy, f"{v:.1f}", va="center", ha="left", fontsize=6.4, color=INK,
                fontweight="bold" if ours and g == "Fusion" and "Gemma" in lab else "normal")
        ax.text(-1.2, yy, lab, va="center", ha="right", fontsize=6.6, color=INK, fontweight="bold" if ours else "normal")
    for g, yy in gy.items():
        ax.text(-1.2, yy + 0.05, g, va="center", ha="right", fontsize=6.6, color=INK2, style="italic")
    tf = [r for _, r in pos if r[1] == "TF-IDF"][0][2][0]
    ax.axvline(tf, color=INK2, lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.text(tf, -0.9, f"TF-IDF {tf:.1f}", ha="center", va="bottom", fontsize=5.6, color=INK2)
    ax.set_xlim(0, 92); ax.set_ylim(y - 0.2, -1.0)
    ax.set_xticks([0, 20, 40, 60, 80]); ax.set_yticks([])
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Test primary Hit@10 (%); whiskers: 95% bootstrap CI", fontsize=6.6, color=INK2, labelpad=2)
    fig.subplots_adjust(left=0.335, right=0.985, top=0.975, bottom=0.12)
    fig.savefig(os.path.join(HERE, "models_bar.pdf")); fig.savefig(os.path.join(HERE, "models_bar.png"), dpi=200)
    plt.close(fig)


def by_panel():
    p = pd.read_csv(os.path.join(RES, "paper", "by_panel.csv"), index_col=0)
    cols = [("pc_recency", "Product\ncode"), ("tfidf", "TF-IDF"), ("splade_zs", "SPLADE"), ("nomic_zs", "nomic"),
            ("f2llm_zs", "F2LLM"), ("bge", "bge"), ("nomic_li", "nomic-LI"), ("splade", "SPLADE"),
            ("f2llm", "F2LLM"), ("gemma", "Embed-\nGemma"), ("ens_tuned_gemma", "Ensemble\n(final)")]
    singles = ["tfidf", "splade_zs", "nomic_zs", "f2llm_zs", "bge", "nomic_li", "splade", "f2llm", "gemma"]
    body = p.drop(index="All").sort_values("ens_tuned_gemma", ascending=False)
    body = body.rename(index={"Unknown": "(panel not recorded)", "Gastroenterology, Urology": "Gastroent., Urology",
                              "General, Plastic Surgery": "General, Plastic Surg."})
    table = pd.concat([body, p.loc[["All"]].rename(index={"All": "All test queries"})])
    vals = table[[c for c, _ in cols]].values
    nr, nc = vals.shape
    cmap = LinearSegmentedColormap.from_list("seqblue", RAMP)
    lo, hi = 55.0, 92.0
    fig, ax = plt.subplots(figsize=(5.5, 2.95))
    for i in range(nr):
        yy = i + (0.35 if i == nr - 1 else 0)
        best = max(singles, key=lambda c: table.iloc[i][c])
        for j, (c, _) in enumerate(cols):
            v = vals[i, j]; t = float(min(max((v - lo) / (hi - lo), 0.0), 1.0))
            xx = j + (0.25 if j >= 1 else 0) + (0.25 if j >= 5 else 0) + (0.25 if j >= 10 else 0)
            ax.add_patch(plt.Rectangle((xx, yy), 0.96, 0.92, color=cmap(t), lw=0))
            if c == best:
                ax.add_patch(plt.Rectangle((xx + 0.03, yy + 0.03), 0.90, 0.86, fill=False, ec=INK, lw=0.8))
            ax.text(xx + 0.48, yy + 0.47, f"{v:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if t > 0.55 else INK, fontweight="bold" if c == best or j == nc - 1 else "normal")
        ax.text(-0.15, yy + 0.47, f"{table.index[i]}  ({int(table.iloc[i]['n'])})", ha="right", va="center", fontsize=6,
                color=INK, fontweight="bold" if i == nr - 1 else "normal")
    for j, (c, lab) in enumerate(cols):
        xx = j + (0.25 if j >= 1 else 0) + (0.25 if j >= 5 else 0) + (0.25 if j >= 10 else 0)
        ax.text(xx + 0.48, -0.25, lab, ha="center", va="bottom", fontsize=5.8, color=INK, linespacing=0.95)
    for x0, x1, lab in [(1.25, 5.21, "untuned"), (5.5, 10.46, "fine-tuned (ours)"), (10.75, 11.71, "")]:
        if lab:
            ax.plot([x0, x1], [-1.35, -1.35], color=INK2, lw=0.5)
            ax.text((x0 + x1) / 2, -1.45, lab, ha="center", va="bottom", fontsize=5.8, color=INK2, style="italic")
    ax.set_xlim(-4.45, 12.05); ax.set_ylim(nr + 0.45, -2.0); ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(os.path.join(HERE, "by_panel.pdf")); fig.savefig(os.path.join(HERE, "by_panel.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    models_bar(); by_panel()
    print("wrote", [f for f in os.listdir(HERE) if f.endswith((".pdf", ".png"))])
