"""Original-query RRF subsets and per-query test ranks from the saved embeddings (CPU, no model is loaded).

  python analysis/run_analysis.py --data V2_DIR --emb EMB_DIR --tfidf-cache tfidf.pkl --work WORK --out analysis/results

  V2_DIR   gs://BUCKET/v2/ (corpus.parquet, queries.parquet)
  EMB_DIR  gs://BUCKET/embeddings/ (f2llm-v2-0.6b-ft, splade-v2-distill-ft, bge-base-primary-1ep)
  WORK     scratch: each member's top-100 lists and metrics (top_<member>_<split>.npy, the layout tune_fusion.py reads)
  out      small files meant for the repository:
             combos.csv          every RRF subset of {tfidf, f2llm, splade, bge} + the tuned fusion, dev and test
             per_query_test.csv  one row per test query with a primary: member and ensemble ranks + query traits
                                 (the traits feed analysis/masked_subsets.py)
Stages are cached in WORK, so a rerun after the first (about 15 min on 4 CPU threads) takes about a minute.
"""
import argparse, itertools, os, re, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import ensemble as EN
import evallib as E

MEMBERS = ["tfidf", "f2llm", "splade", "bge"]     # bge = the milestone model, bge-base-primary-1ep
CHOSEN = ["tfidf", "f2llm", "splade"]             # the run's dev selection
STOP = {"system", "device", "with", "and", "for", "the", "model", "models", "series", "kit", "set", "test", "assay",
        "plus", "pro", "ii", "iii"}


def member_tops(a, queries):
    """{split: {member: top-100 array}} and {split: member summary rows}, cached in --work."""
    tops, rows, ens = {}, {}, None
    for split in ("dev", "test"):
        paths = {m: os.path.join(a.work, f"top_{m}_{split}.npy") for m in MEMBERS}
        summ = os.path.join(a.work, f"members_{split}.csv")
        if not (all(os.path.exists(p) for p in paths.values()) and os.path.exists(summ)):
            ens = ens or EN.Ensemble(a.data, a.emb, MEMBERS, device="cpu", tfidf_cache=a.tfidf_cache)
            s, t = ens.evaluate(split, queries)
            for m in MEMBERS:
                np.save(paths[m], t[m])
            s.iloc[:-1].assign(combo=MEMBERS).to_csv(summ, index=False)
        tops[split] = {m: np.load(p) for m, p in paths.items()}
        rows[split] = pd.read_csv(summ)
    return tops, rows


def fuse(tops, members, n, k=EN.RRF_K, weights=None):
    e = EN.Ensemble.__new__(EN.Ensemble); e.members, e.n = list(members), n
    e.rrf_k, e.weights = float(k), {m: float((weights or {}).get(m, 1.0)) for m in members}
    return e.rrf_fn(tops)


def combos(a, corpus, qs, tops, rows):
    out = os.path.join(a.work, "combos.csv")
    if os.path.exists(out):
        return pd.read_csv(out)
    R = []
    tuned = EN.FUSION["tuned"]
    for split in ("dev", "test"):
        R += rows[split].to_dict("records")
        for n in (2, 3, 4):
            for sub in itertools.combinations(MEMBERS, n):
                name = "+".join(sub)
                df, _ = E.evaluate(fuse(tops[split], sub, len(corpus)), corpus, qs[split], name)
                R.append(dict(E.summarize(df, name).iloc[0], combo=name))
        name = "+".join(CHOSEN) + " (tuned: k10, tfidf 1.1, f2llm 1, splade 0.6)"
        df, _ = E.evaluate(fuse(tops[split], CHOSEN, len(corpus), tuned["rrf_k"], tuned["weights"]), corpus, qs[split], name)
        R.append(dict(E.summarize(df, name).iloc[0], combo=name))
    R = pd.DataFrame(R); R.to_csv(out, index=False)
    return R


def per_query(a, corpus, q, tops):
    """Test queries with a primary: rank of the primary in each member (101 = outside its top 100), in the plain and
    the tuned ensemble (exact, from evallib.evaluate), and the query traits used in the error analysis."""
    kidx = {k: i for i, k in enumerate(corpus.k)}
    keep = q.primary.apply(lambda p: isinstance(p, str)).values
    r = q[keep].reset_index(drop=True)
    prim = np.array([kidx[p] for p in r.primary])
    for m in CHOSEN:
        t = tops[m][keep]; hit = t == prim[:, None]
        r[m] = np.where(hit.any(1), hit.argmax(1) + 1, 101)
    tuned = EN.FUSION["tuned"]
    for name, (k, w) in {"ens": (EN.RRF_K, None), "ens_tuned": (tuned["rrf_k"], tuned["weights"])}.items():
        df, _ = E.evaluate(fuse(tops, CHOSEN, len(corpus), k, w), corpus, q, name)
        r[name] = (1 / df.prim_mrr[keep].values).round().astype(int)
    c = corpus.set_index("k"); p = c.loc[r.primary]
    r["p_product_code"] = p.product_code.values; r["p_date"] = p.date.values
    r["p_device_name"] = p.device_name.values; r["p_len"] = p.text.str.len().values
    r["same_pc"] = r.p_product_code == r.product_code
    r["gap_y"] = ((pd.to_datetime(r.date) - pd.to_datetime(r.p_date)).dt.days / 365.25).round(3)
    r["q_len"] = r["query"].str.len()
    r["k_in_text"] = [pk in t for pk, t in zip(r.primary, r["query"])]

    def name_overlap(name, text):   # share of the predicate name's distinctive words (>= 4 letters) in the summary
        toks = [t for t in re.findall(r"[a-z0-9]+", str(name).lower()) if len(t) >= 4 and t not in STOP]
        return float(np.mean([t in text.lower() for t in toks])) if toks else np.nan
    r["name_in_text"] = [name_overlap(n, t) for n, t in zip(r.p_device_name, r["query"])]
    r["named"] = r.name_in_text >= 0.5

    def pat(x):
        hits = [m for m in CHOSEN if x[m] <= 10]
        return "all three" if len(hits) == 3 else ("none" if not hits else " + ".join(hits) + (" only" if len(hits) == 1 else ""))
    r["pattern"] = r.apply(pat, axis=1)
    r["len_bin"] = pd.qcut(r.q_len, 4, labels=["shortest 25%", "short-mid", "mid-long", "longest 25%"]).astype(str)
    r["crowd"] = pd.cut(r.n_same_code_candidates, [-1, 20, 100, 300, 1e9],
                        labels=["<=20", "21-100", "101-300", ">300"]).astype(str)
    r["gap_bin"] = pd.cut(r.gap_y, [-1, 2, 5, 10, 100], labels=["<=2 y", "2-5 y", "5-10 y", ">10 y"]).astype(str)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--tfidf-cache")
    ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    corpus = pd.read_parquet(os.path.join(a.data, "corpus.parquet"),
                             columns=["k", "date", "product_code", "panel", "device_name", "text"])
    _, queries = E.load_v2(a.data)
    qs = {s: queries[queries.split == s].reset_index(drop=True) for s in ("dev", "test")}
    tops, rows = member_tops(a, queries)

    R = combos(a, corpus, qs, tops, rows)
    R.drop(columns=[c for c in ("note", "hours") if c in R]).to_csv(os.path.join(a.out, "combos.csv"), index=False)
    W = R.pivot_table(index="combo", columns="split", values=["prim_hit10", "recall10", "hit1", "mrr"])
    print((100 * W.sort_values(("prim_hit10", "dev"), ascending=False)).round(2).to_string())

    r = per_query(a, corpus, qs["test"], tops["test"])
    keep_cols = ["k", "date", "panel", "product_code", "primary", "p_date", "p_product_code", "p_device_name",
                 "tfidf", "f2llm", "splade", "ens", "ens_tuned", "pattern", "same_pc", "gap_y", "q_len", "p_len",
                 "n_candidates", "n_same_code_candidates", "name_in_text", "named", "k_in_text"]
    r[keep_cols].rename(columns={"tfidf": "rank_tfidf", "f2llm": "rank_f2llm", "splade": "rank_splade",
                                 "ens": "rank_ensemble", "ens_tuned": "rank_ensemble_tuned"}).to_csv(
        os.path.join(a.out, "per_query_test.csv"), index=False)
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
