"""Score the final system once on test: the four-member fusion chosen on dev (tune_fusion.py --dev-only, wide grid).

  python analysis/final_fusion.py --data V2 --work WORK --out analysis/results/paper
WORK holds top_<member>_<split>.npy for tfidf, f2llm, splade, gemma (run_analysis.py / paper_analysis.py).
Writes final_fusion.json (dev and test metrics with CIs, paired bootstrap against the tuned three-member fusion and
plain RRF) and ens_tuned_gemma_ranks.csv (test primary rank per query, for the per-panel table).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
import ensemble as EN, evallib as E

FINAL = {"rrf_k": 10, "weights": {"tfidf": 2.8, "f2llm": 1.0, "splade": 1.8, "gemma": 2.0}}   # dev choice
SYSTEMS = {"plain3": (["tfidf", "f2llm", "splade"], 60, None),
           "tuned3": (["tfidf", "f2llm", "splade"], 10, {"tfidf": 1.1, "f2llm": 1.0, "splade": 0.6}),
           "final4": (["tfidf", "f2llm", "splade", "gemma"], FINAL["rrf_k"], FINAL["weights"])}

def fuse(tops, members, n, k, w):
    e = EN.Ensemble.__new__(EN.Ensemble); e.members, e.n = members, n
    e.rrf_k, e.weights = float(k), {m: float((w or {}).get(m, 1.0)) for m in members}
    return e.rrf_fn(tops)

ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--work"); ap.add_argument("--out"); a = ap.parse_args()
corpus = pd.read_parquet(os.path.join(a.data, "corpus.parquet"), columns=["k", "date", "product_code"])
_, queries = E.load_v2(a.data); rng = np.random.default_rng(0); res = {"final": FINAL}
for split in ("dev", "test"):
    q = queries[queries.split == split].reset_index(drop=True)
    tops = {m: np.load(os.path.join(a.work, f"top_{m}_{split}.npy")) for m in ("tfidf", "f2llm", "splade", "gemma")}
    dfs = {name: E.evaluate(fuse(tops, mem, len(corpus), k, w), corpus, q, name)[0] for name, (mem, k, w) in SYSTEMS.items()}
    r = {}
    for name, df in dfs.items():
        s = E.summarize(df, name).iloc[0]
        r[name] = {c: float(s[c]) for c in ("prim_hit10", "prim_hit10_lo", "prim_hit10_hi", "prim_hit1", "recall10", "hit1", "mrr")}
    wp = dfs["final4"].prim_hit10.notna()
    for base in ("plain3", "tuned3"):
        d = (dfs["final4"].prim_hit10 - dfs[base].prim_hit10)[wp].values
        bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
        r[f"final4_minus_{base}"] = {"mean": float(d.mean()), "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
                                     "gained": int((d > 0).sum()), "lost": int((d < 0).sum())}
    res[split] = r
    print(split, {n: round(100 * v["prim_hit10"], 2) for n, v in r.items() if "prim_hit10" in v},
          {n: [round(100 * v["mean"], 2)] + [round(100 * x, 2) for x in v["ci95"]] for n, v in r.items() if "mean" in v})
    if split == "test":
        keep = wp.values
        pd.DataFrame({"k": q.k[keep], "rank": (1 / dfs["final4"].prim_mrr[keep]).round().astype(int)}).to_csv(
            os.path.join(a.out, "ens_tuned_gemma_ranks.csv"), index=False)
json.dump(res, open(os.path.join(a.out, "final_fusion.json"), "w"), indent=1)
