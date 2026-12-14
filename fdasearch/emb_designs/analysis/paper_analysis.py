"""Numbers for the final paper that run_analysis.py does not produce (CPU, from saved embeddings and rank files).

  python analysis/paper_analysis.py --data V2_DIR --emb EMB_DIR --tfidf-cache tfidf.pkl --work WORK \
      --bucket-ranks RANKS_DIR --out analysis/results/paper

  WORK          run_analysis.py's work folder (top-100 lists of tfidf, f2llm, splade, bge; reused, not recomputed)
  EMB_DIR       must also hold embeddinggemma-300m-510k-ft/ (EmbeddingGemma fine-tuned by the team, PR #8)
  RANKS_DIR     per-query rank files copied from the training runs' results/*/ranks/ in the bucket:
                  li_models__nomic-li-ft.test.json, emb_codefuse-ai__F2LLM-v2-0.6B.test.json,
                  emb_nomic-ai__nomic-embed-text-v1.5.test.json,
                  splade_opensearch-project__opensearch-neural-sparse-encoding-v2-distill.test.json
Writes to --out:
  systems.csv          every single system and the product-code baseline, dev and test, with bootstrap CIs
  combos_gemma.csv     plain-RRF subsets that add EmbeddingGemma-ft to {tfidf, f2llm, splade, bge}, dev and test
  per_query_ranks.csv  test queries with a primary: rank of the primary in every system (101 = outside a top 100)
  by_panel.csv         test primary Hit@10 per review panel and system (panels with >= 50 queries, plus All)
The tuned 4-member fusion is chosen separately with tune_fusion.py (see analysis/README.md).
"""
import argparse, itertools, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import ensemble as EN
import evallib as E

GEMMA = "embeddinggemma-300m-510k-ft"
BASE = ["tfidf", "f2llm", "splade", "bge"]


def fuse(tops, members, n, k=EN.RRF_K, weights=None):
    e = EN.Ensemble.__new__(EN.Ensemble); e.members, e.n = list(members), n
    e.rrf_k, e.weights = float(k), {m: float((weights or {}).get(m, 1.0)) for m in members}
    return e.rrf_fn(tops)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--tfidf-cache")
    ap.add_argument("--work", required=True); ap.add_argument("--bucket-ranks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    corpus = pd.read_parquet(os.path.join(a.data, "corpus.parquet"),
                             columns=["k", "date", "product_code", "panel", "device_name", "text"])
    _, queries = E.load_v2(a.data)
    qs = {s: queries[queries.split == s].reset_index(drop=True) for s in ("dev", "test")}
    n = len(corpus)
    rows, tops, dfs = [], {}, {}

    # --- members: cached top-100 lists for the four base members, computed here for EmbeddingGemma-ft
    ens = None
    for split in ("dev", "test"):
        tops[split] = {m: np.load(os.path.join(a.work, f"top_{m}_{split}.npy")) for m in BASE}
        p = os.path.join(a.work, f"top_gemma_{split}.npy"); pdf = os.path.join(a.work, f"gemma_{split}.pkl")
        if not (os.path.exists(p) and os.path.exists(pdf)):
            ens = ens or EN.Ensemble(a.data, a.emb, [GEMMA], device="cpu")
            from embed import load_rep
            rep = load_rep(ens.reps[GEMMA]["dir"], f"queries_{split}", "st")
            ids = json.load(open(os.path.join(ens.reps[GEMMA]["dir"], f"queries_{split}_ids.json")))
            assert ids == qs[split].k.tolist(), "gemma query rows do not match queries.parquet"
            df, t = E.evaluate(ens.score_fn(GEMMA, rep, int(qs[split].n_candidates.max())), corpus, qs[split], "gemma")
            np.save(p, t); df.to_pickle(pdf)
        tops[split]["gemma"] = np.load(p); dfs[(split, "gemma")] = pd.read_pickle(pdf)

    # --- product-code browsing (Julianna's pc_recency.py rule): same code first, newest first, no text
    pcs = corpus.product_code.values; recency = 0.5 * np.arange(n) / n
    for split in ("dev", "test"):
        q = qs[split]
        df, _ = E.evaluate(lambda qi: (pcs == q.product_code[qi]).astype(float) + recency, corpus, q, "pc_recency")
        dfs[(split, "pc_recency")] = df

    # --- single systems with CIs
    members = pd.concat([pd.read_csv(os.path.join(a.work, f"members_{s}.csv")) for s in ("dev", "test")])
    systems = [members.drop(columns=[c for c in ("note", "hours", "combo") if c in members])]
    for (split, name), df in dfs.items():
        systems.append(E.summarize(df.assign(split=split), name))
    S = pd.concat(systems, ignore_index=True)
    S.to_csv(os.path.join(a.out, "systems.csv"), index=False)
    print((100 * S.set_index(["method", "split"])[["prim_hit10", "prim_hit10_lo", "prim_hit10_hi", "recall10", "mrr"]]).round(2).to_string())

    # --- plain-RRF subsets that include EmbeddingGemma-ft
    out = os.path.join(a.out, "combos_gemma.csv")
    if not os.path.exists(out):
        R = []
        for split in ("dev", "test"):
            for r in range(1, len(BASE) + 1):
                for sub in itertools.combinations(BASE, r):
                    mem = list(sub) + ["gemma"]; name = "+".join(mem)
                    df, _ = E.evaluate(fuse(tops[split], mem, n), corpus, qs[split], name)
                    R.append(dict(E.summarize(df, name).iloc[0], combo=name))
        pd.DataFrame(R).drop(columns=["note", "hours"], errors="ignore").to_csv(out, index=False)
    R = pd.read_csv(out)
    W = R.pivot_table(index="combo", columns="split", values=["prim_hit10", "recall10"])
    print((100 * W.sort_values(("prim_hit10", "dev"), ascending=False)).round(2).to_string())

    # --- per-query primary ranks on test, every system we can score per query
    q = qs["test"]; kidx = {k: i for i, k in enumerate(corpus.k)}
    keep = q.primary.apply(lambda p: isinstance(p, str)).values
    r = q.loc[keep, ["k", "panel", "product_code", "primary"]].reset_index(drop=True)
    prim = np.array([kidx[p] for p in r.primary])
    for m in BASE + ["gemma"]:
        t = tops["test"][m][keep]; hit = t == prim[:, None]
        r[m] = np.where(hit.any(1), hit.argmax(1) + 1, 101)
    r["pc_recency"] = (1 / dfs[("test", "pc_recency")].prim_mrr[keep].values).round().astype(int)
    for name, f in {"nomic_li": "li_models__nomic-li-ft.test.json",
                    "f2llm_zs": "emb_codefuse-ai__F2LLM-v2-0.6B.test.json",
                    "nomic_zs": "emb_nomic-ai__nomic-embed-text-v1.5.test.json",
                    "splade_zs": "splade_opensearch-project__opensearch-neural-sparse-encoding-v2-distill.test.json"}.items():
        d = json.load(open(os.path.join(a.bucket_ranks, f)))
        r[name] = [min(int(d[k]["primary"]), 101) for k in r.k]
    pq = pd.read_csv(os.path.join(HERE, "analysis", "results", "per_query_test.csv")).set_index("k")
    r["ens"] = r.k.map(pq.rank_ensemble).values; r["ens_tuned"] = r.k.map(pq.rank_ensemble_tuned).values
    tuned_g = os.path.join(a.out, "ens_tuned_gemma_ranks.csv")   # written after the dev choice (README)
    if os.path.exists(tuned_g):
        g = pd.read_csv(tuned_g).set_index("k"); r["ens_tuned_gemma"] = r.k.map(g["rank"]).values
    r.to_csv(os.path.join(a.out, "per_query_ranks.csv"), index=False)

    sysc = [c for c in r.columns if c not in ("k", "panel", "product_code", "primary")]
    hit = (r[sysc] <= 10).astype(float)
    hit["panel"] = r.panel
    big = r.panel.value_counts(); big = big[big >= 50].index
    P = hit[hit.panel.isin(big)].groupby("panel").mean() * 100
    P.loc["All"] = hit[sysc].mean() * 100
    P.insert(0, "n", list(r.panel.value_counts()[P.index[:-1]]) + [len(r)])
    P.round(2).to_csv(os.path.join(a.out, "by_panel.csv"))
    print(P.round(1).to_string())


if __name__ == "__main__":
    main()
