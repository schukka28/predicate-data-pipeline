"""Subset analysis on the brand-masked test queries: query traits (Table) and review panels (Figure).

  python fdasearch/emb_designs/analysis/masked_subsets.py      (needs pandas, matplotlib)

Inputs (committed):
  results/paper/masked_test/devtest/per_query_test.csv   masked and original primary ranks per system (masked_test_eval.py)
  results/per_query_test.csv                              per-query traits, defined on the ORIGINAL query text
                                                          (named, same_pc, n_same_code_candidates, gap_y; run_analysis.py)
  results/paper/per_query_ranks.csv                       review panel and product-code browsing rank (pc_recency);
                                                          browsing reads no query text, so masking does not change it
Outputs:
  results/paper/masked_test/by_trait_masked.csv, by_panel_masked.csv   test primary Hit@10 (%) per subset and system
  results/paper/masked_test/compare_masked.json   the final system vs TF-IDF query by query (paper Sections 5.3-5.4)
  docs/paper/final/figures/by_panel_masked.pdf / .png                  the compact panel figure
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.abspath(os.path.join(HERE, "..", "..", "..", "docs", "paper", "final", "figures"))
OUT = os.path.join(RES, "paper", "masked_test")

SYS = {"pc_recency": "Product code", "masked:tfidf": "TF-IDF", "masked:splade": "SPLADE-ft", "masked:f2llm": "F2LLM-ft",
       "masked:gemma": "Gemma-ft", "masked:final4": "Final"}
SINGLES = ["masked:tfidf", "masked:splade", "masked:f2llm", "masked:gemma"]
# The eight panels shown: the four largest (54% of test queries), the two where fusion gains most over the best single
# model (Dental, Anesthesiology), where dense embedders beat TF-IDF most (Gastroenterology/Urology), and the hardest
# panel, which also has the most cross-company predicates (Physical Medicine). Panels with < 150 queries are left out.
PANELS = ["Radiology", "Orthopedic", "Cardiovascular", "General, Plastic Surgery", "Gastroenterology, Urology",
          "Dental", "Anesthesiology", "Physical Medicine"]

INK, INK2 = "#191919", "#666666"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Arial", "DejaVu Sans"],
                     "font.size": 7, "pdf.fonttype": 42})


def load():
    m = pd.read_csv(os.path.join(OUT, "devtest", "per_query_test.csv"))
    m = m[m.primary.notna()]
    t = pd.read_csv(os.path.join(RES, "per_query_test.csv"))
    p = pd.read_csv(os.path.join(RES, "paper", "per_query_ranks.csv"))
    d = m.merge(t[["k", "same_pc", "gap_y", "n_same_code_candidates", "named"]], on="k", how="left") \
         .merge(p[["k", "panel", "pc_recency"]], on="k", how="left")
    assert len(d) == 4843 and d[["named", "panel"]].notna().all().all()
    return d


def hit10(g, cols):
    return {c: round(100 * float((g[c] <= 10).mean()), 1) for c in cols}


def traits(d):
    subs = [("All", d.k.notna()), ("Named", d.named), ("Not named", ~d.named), ("Same code", d.same_pc),
            ("Other code", ~d.same_pc), ("Pool <=20", d.n_same_code_candidates <= 20),
            ("Pool >300", d.n_same_code_candidates > 300), ("Age <=2 y", d.gap_y <= 2), ("Age >10 y", d.gap_y > 10),
            ("Other company", d.other_company.astype(bool))]
    rows = []
    for name, msk in subs:
        g = d[msk]
        r = {"subset": name, "n": len(g), **{SYS[c]: v for c, v in hit10(g, list(SYS)).items()},
             "Final, original queries": round(100 * float((g["orig:final4"] <= 10).mean()), 1)}
        rows.append(r)
    return pd.DataFrame(rows)


def panels(d):
    rows = []
    for pn in PANELS + ["All"]:
        g = d if pn == "All" else d[d.panel == pn]
        r = {"panel": pn, "n": len(g), **hit10(g, list(SYS))}
        best = max(SINGLES, key=lambda c: r[c])
        r["best_single"] = SYS[best]; r["gain_over_best"] = round(r["masked:final4"] - r[best], 1)
        rows.append(r)
    return pd.DataFrame(rows)


def compare(d):
    """Paper Sections 5.3-5.4: which queries the final system and TF-IDF solve, fusion by agreement, panel wins."""
    pct = lambda m: round(100 * float(m.mean()), 1)
    f, t = d["masked:final4"], d["masked:tfidf"]
    both = (f <= 10) & (t <= 10)
    n_hit = sum((d[c] <= 10).astype(int) for c in SINGLES)
    same = ~d.other_company.astype(bool)
    big = d.groupby("panel").filter(lambda g: len(g) >= 50)
    wins = [float((g["masked:final4"] <= 10).mean()) > max(float((g[c] <= 10).mean()) for c in SINGLES)
            for _, g in big.groupby("panel")]
    return {
        "n": len(d),
        "final_only_hit10_pct": pct((f <= 10) & (t > 10)), "tfidf_only_hit10_pct": pct((t <= 10) & (f > 10)),
        "mean_rank_when_both_hit10": {"final": round(float(f[both].mean()), 2), "tfidf": round(float(t[both].mean()), 2)},
        "top100_pct": {"final": pct(f <= 100), "tfidf": pct(t <= 100)},
        "all_four_singles_hit10_pct": pct(n_hit == 4), "final_hit10_when_all_four_pct": pct(f[n_hit == 4] <= 10),
        "one_single_hit10_pct": pct(n_hit == 1), "final_hit10_when_one_pct": pct(f[n_hit == 1] <= 10),
        "any_single_hit10_pct (oracle)": pct(n_hit >= 1),
        "same_company_pct": {"named": pct(same[d.named]), "not_named": pct(same[~d.named])},
        "panels_with_50_plus_queries": len(wins), "panels_final_beats_best_single": int(sum(wins)),
    }


def figure(P):
    body = P[P.panel != "All"].sort_values("masked:final4", ascending=False)
    table = pd.concat([body, P[P.panel == "All"]]).reset_index(drop=True)
    table["label"] = table.panel.replace({"All": "All test queries", "Gastroenterology, Urology": "Gastroent., Urology",
                                          "General, Plastic Surgery": "General, Plastic Surg."})
    cols = list(SYS)
    heads = ["Product\ncode", "TF-IDF", "SPLADE", "F2LLM", "Embed-\nGemma", "Final\nsystem", "Final vs.\nbest single"]
    cmap = LinearSegmentedColormap.from_list("seqblue", RAMP)
    lo, hi = 50.0, 88.0
    fig, ax = plt.subplots(figsize=(4.9, 2.05))
    nr = len(table)
    xpos = lambda j: j + (0.25 if j >= 1 else 0) + (0.25 if j >= 2 else 0) + (0.25 if j >= 5 else 0) + (0.25 if j >= 6 else 0)
    for i, r in table.iterrows():
        yy = i + (0.3 if i == nr - 1 else 0)
        best = max(SINGLES, key=lambda c: r[c])
        for j, c in enumerate(cols):
            v = r[c]; t = float(min(max((v - lo) / (hi - lo), 0.0), 1.0))
            xx = xpos(j)
            ax.add_patch(plt.Rectangle((xx, yy), 0.96, 0.9, color=cmap(t) if c != "pc_recency" else "#efefef", lw=0))
            if c == best:
                ax.add_patch(plt.Rectangle((xx + 0.04, yy + 0.04), 0.88, 0.82, fill=False, ec=INK, lw=0.8))
            dark = t > 0.55 and c != "pc_recency"
            ax.text(xx + 0.48, yy + 0.46, f"{v:.1f}", ha="center", va="center", fontsize=6.0,
                    color="white" if dark else INK, fontweight="bold" if c in (best, "masked:final4") else "normal")
        ax.text(xpos(6) + 0.48, yy + 0.46, f"{r['gain_over_best']:+.1f}", ha="center", va="center", fontsize=6.2, color=INK)
        ax.text(-0.15, yy + 0.46, f"{r['label']}  ({r['n']:,})", ha="right", va="center", fontsize=6.2, color=INK,
                fontweight="bold" if i == nr - 1 else "normal")
    for j, lab in enumerate(heads):
        ax.text(xpos(j) + 0.48, -0.2, lab, ha="center", va="bottom", fontsize=5.9, color=INK, linespacing=0.95)
    ax.plot([xpos(2), xpos(4) + 0.96], [-1.2, -1.2], color=INK2, lw=0.5)
    ax.text((xpos(2) + xpos(4) + 0.96) / 2, -1.28, "fine-tuned", ha="center", va="bottom", fontsize=5.9, color=INK2, style="italic")
    ax.set_xlim(-3.55, xpos(6) + 1.05); ax.set_ylim(nr + 0.35, -1.75); ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    # crop to the visible elements only (the invisible axes would otherwise leave a wider left margin), equal pad
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    from matplotlib.transforms import Bbox
    bb = Bbox.union([a.get_window_extent(rend) for a in ax.texts + ax.patches + ax.lines])
    bb = bb.transformed(fig.dpi_scale_trans.inverted()).padded(0.03)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"by_panel_masked.{ext}"), dpi=220, bbox_inches=bb)
    plt.close(fig)


if __name__ == "__main__":
    d = load()
    T = traits(d); T.to_csv(os.path.join(OUT, "by_trait_masked.csv"), index=False)
    P = panels(d); P.to_csv(os.path.join(OUT, "by_panel_masked.csv"), index=False)
    figure(P)
    C = compare(d)
    json.dump(C, open(os.path.join(OUT, "compare_masked.json"), "w"), indent=1)
    pd.set_option("display.width", 220)
    print(T.to_string(index=False)); print(P.to_string(index=False)); print(json.dumps(C, indent=1))
