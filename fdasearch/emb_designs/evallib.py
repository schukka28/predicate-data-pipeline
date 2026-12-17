"""Data loading and evaluation for the fdasearch v2 bundle (corpus.parquet + queries.parquet).

Isolated copy: nothing here imports or changes fdasearch/scripts. `evaluate`, `rrf_scores_fn`, `bootstrap_ci` and
`summarize` reproduce fdasearch/scripts/run_baselines.py line for line (output paths are a parameter instead of a module
global); tests/test_parity.py checks that both give identical results, and the runner checks the whole loader against
the published v2 reference metrics (TF-IDF must match to the fourth decimal) before any GPU time is spent.

Evaluation contract (same as the v2 reference run):
  candidates of a query = corpus[:n_candidates], the devices dated strictly before the subject (corpus is date-sorted),
  the subject itself excluded; gold = `positives` (all in-corpus cited predicates); `primary` scored alone in prim_*.
"""
import json, os, re
from bisect import bisect_left

import numpy as np
import pandas as pd

METRIC_COLS = ["recall10", "recall50", "hit1", "hit10", "hit100", "mrr", "prim_hit1", "prim_hit10", "prim_mrr"]


# ----------------------------------------------------------------------------------------------------------- data
def load_v2(data_dir):
    """corpus: one row per device, date-sorted, with `text`; queries: train+dev+test with `query`, `positives` (list),
    `primary` (str or None), `n_candidates`, `n_same_code_candidates` and `cited` (every K-number the subject cites)."""
    corpus = pd.read_parquet(os.path.join(data_dir, "corpus.parquet"),
                             columns=["k", "date", "product_code", "panel", "device_name", "text", "cited"])
    q = pd.read_parquet(os.path.join(data_dir, "queries.parquet"))
    assert corpus.k.is_unique, "duplicate K-numbers in corpus"
    assert corpus.date.is_monotonic_increasing, "corpus must be sorted by date (candidates = a prefix of it)"
    kset = set(corpus.k)
    dates = corpus.date.tolist()
    cited_of = dict(zip(corpus.k, corpus.cited))
    # rows of each product code with their dates, for the same-code pool size used in the report breakdowns
    pc_dates = {pc: sorted(g.tolist()) for pc, g in corpus.groupby("product_code").date}
    rows = []
    for r in q.itertuples(index=False):
        positives = [p for p in r.positives if p in kset]
        if not positives:
            continue  # not retrievable (does not happen in v2; kept for parity with the original baseline evaluator)
        primary = r.primary if isinstance(r.primary, str) and r.primary in kset else None
        cited = set(positives)
        for extra in (r.predicates_all, r.references, cited_of.get(r.k)):
            if extra is not None:
                cited |= set(extra)
        rows.append(dict(
            k=r.k, split=r.split, date=r.date, product_code=r.product_code, panel=r.panel, query=r.query,
            positives=positives, primary=primary, n_candidates=bisect_left(dates, r.date),
            n_same_code_candidates=bisect_left(pc_dates.get(r.product_code, []), r.date), cited=sorted(cited),
        ))
    queries = pd.DataFrame(rows)
    return corpus, queries


def check_invariants(corpus, queries):
    """Leakage and contract checks; raises on any violation."""
    date_of = dict(zip(corpus.k, corpus.date))
    kidx = {k: i for i, k in enumerate(corpus.k)}
    for r in queries.itertuples():
        for p in r.positives:
            assert date_of[p] < r.date, f"positive {p} not earlier than subject {r.k}"
            assert kidx[p] < r.n_candidates, f"positive {p} outside the candidate prefix of {r.k}"
        assert r.k not in r.positives, f"{r.k} cites itself"
    tr, dv, te = (queries[queries.split == s] for s in ("train", "dev", "test"))
    assert tr.date.max() < dv.date.min() and dv.date.max() < te.date.min(), "split windows overlap"
    assert not (set(tr.k) & set(dv.k) | set(tr.k) & set(te.k) | set(dv.k) & set(te.k)), "a subject is in two splits"


# ----------------------------------------------------------------------------------------------------------- eval
def safe_name(method):
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", method.replace("/", "__"))


def evaluate(scores_fn, corpus, queries, method, pc_filter=False, out_dir=None):
    """scores_fn(qi) -> np.array of scores over corpus rows (higher better). Same logic as run_baselines.evaluate."""
    kidx = {k: i for i, k in enumerate(corpus.k)}
    pcs = corpus.product_code.values
    pos_idx = np.arange(len(corpus))
    rows = []
    rank_dump = {}
    top = np.full((len(queries), 100), -1, dtype=np.int32)
    for qi, q in enumerate(queries.itertuples()):
        s = np.asarray(scores_fn(qi), dtype=np.float64).copy()
        valid = pos_idx < q.n_candidates
        if pc_filter:
            valid &= pcs == q.product_code
        s[~valid] = -np.inf
        if q.k in kidx:
            s[kidx[q.k]] = -np.inf
        order = np.argsort(-s, kind="stable")
        top[qi] = order[:100]
        rank_of = np.empty(len(s), dtype=np.int64); rank_of[order] = np.arange(1, len(s) + 1)
        pos = [kidx[p] for p in q.positives]
        pr = sorted(int(rank_of[i]) for i in pos)
        n_valid = int(valid.sum())
        pr = [r if r <= n_valid else 10 ** 9 for r in pr]
        prim = int(rank_of[kidx[q.primary]]) if isinstance(q.primary, str) else None
        if prim is not None and prim > n_valid: prim = 10 ** 9
        rank_dump[q.k] = {"pos": pr, "primary": prim, "n_valid": n_valid}
        rows.append(dict(
            k=q.k, split=q.split, n_pos=len(pr),
            recall10=sum(r <= 10 for r in pr) / len(pr), recall50=sum(r <= 50 for r in pr) / len(pr),
            hit1=float(pr[0] <= 1), hit10=float(pr[0] <= 10), hit100=float(pr[0] <= 100), mrr=1.0 / pr[0],
            prim_hit1=(None if prim is None else float(prim <= 1)), prim_hit10=(None if prim is None else float(prim <= 10)),
            prim_mrr=(None if prim is None else 1.0 / prim),
        ))
    df = pd.DataFrame(rows)
    if out_dir:
        for sub in ("ranks", "top"):
            os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
        json.dump(rank_dump, open(os.path.join(out_dir, "ranks", f"{method}.json"), "w"))
        np.save(os.path.join(out_dir, "top", f"{method}.npy"), top)
        df.to_csv(os.path.join(out_dir, "ranks", f"{method}.per_query.csv"), index=False)
    return df, top


def rrf_scores_fn(tops, n_docs, k=60):
    """Reciprocal rank fusion over top-100 index arrays (rows aligned with the same queries frame)."""
    def fn(qi):
        s = np.zeros(n_docs)
        for t in tops:
            idx = t[qi]; idx = idx[idx >= 0]
            s[idx] += 1.0 / (k + np.arange(1, len(idx) + 1))
        return s
    return fn


def bootstrap_ci(x, n=1000, seed=0):
    x = np.asarray(x, dtype=float); rng = np.random.default_rng(seed)
    m = np.array([rng.choice(x, len(x)).mean() for _ in range(n)])
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def summarize(df, method, note=""):
    out = []
    for split, g in df.groupby("split"):
        rec = dict(method=method, split=split, n=len(g), n_prim=int(g["prim_hit1"].notna().sum()), note=note)
        for c in METRIC_COLS:
            v = g[c].dropna()
            lo, hi = bootstrap_ci(v)
            rec[c] = round(v.mean(), 4); rec[c + "_lo"] = round(lo, 4); rec[c + "_hi"] = round(hi, 4)
        out.append(rec)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------------------- outputs
def results_json(df, split):
    """Same layout as gs://.../results/ft_bge.json and zeroshot_bge.json (means with bootstrap 95% CIs)."""
    def stat(v):
        v = np.asarray(v, dtype=float); lo, hi = bootstrap_ci(v)
        return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi)}
    g = df[df.split == split]
    wp = g[g.prim_hit1.notna()]
    return {
        f"primary (all {split} queries)": {"n_queries": int(len(g)), "hit@1": stat(g.prim_hit1.fillna(0)),
                                           "hit@10": stat(g.prim_hit10.fillna(0)), "mrr": stat(g.prim_mrr.fillna(0))},
        "primary (queries with a primary)": {"n_queries": int(len(wp)), "hit@1": stat(wp.prim_hit1),
                                             "hit@10": stat(wp.prim_hit10), "mrr": stat(wp.prim_mrr)},
        "all predicates": {"n_queries": int(len(g)), "recall@10": stat(g.recall10), "hit@1": stat(g.hit1),
                           "hit@10": stat(g.hit10), "hit@100": stat(g.hit100), "mrr": stat(g.mrr)},
    }


def fmt(r, c):
    return f"{100*r[c]:.1f} [{100*r[c+'_lo']:.1f}, {100*r[c+'_hi']:.1f}]"


def breakdown_tables(per_query, queries, split="test"):
    """Recall@10 by review panel and by same-product-code pool size (as in the v2 REPORT.md); per_query: name -> df."""
    qmeta = queries.set_index("k")
    qs = queries[queries.split == split]
    lines = [f"## Recall@10 by review panel ({split} split)", ""]
    tab = {}
    for name, d in per_query.items():
        d = d[d.split == split].copy(); d["panel"] = d.k.map(qmeta.panel)
        tab[name] = d.groupby("panel").recall10.mean()
    tab = pd.DataFrame(tab); tab.insert(0, "n", qs.groupby("panel").size()); tab = tab.sort_values("n", ascending=False)
    lines.append("| panel | n | " + " | ".join(tab.columns[1:]) + " |")
    lines.append("|---|---|" + "---|" * (len(tab.columns) - 1))
    for p, r in tab.iterrows():
        lines.append(f"| {p} | {int(r.n)} | " + " | ".join(f"{100*r[c]:.0f}" for c in tab.columns[1:]) + " |")
    lines += ["", f"## Recall@10 by number of earlier same-product-code devices in corpus ({split} split)", ""]
    pc_count = dict(zip(queries.k, queries.n_same_code_candidates))
    bins = [0, 10, 50, 200, 10 ** 9]; labels = ["<10", "10-49", "50-199", "200+"]
    tab = {}
    for name, d in per_query.items():
        d = d[d.split == split].copy()
        d["bin"] = pd.cut(d.k.map(pc_count), bins=bins, labels=labels, right=False)
        tab[name] = d.groupby("bin", observed=True).recall10.mean()
    tab = pd.DataFrame(tab)
    tab.insert(0, "n", pd.cut(qs.k.map(pc_count), bins=bins, labels=labels, right=False).value_counts())
    lines.append("| same-code candidates | n | " + " | ".join(tab.columns[1:]) + " |")
    lines.append("|---|---|" + "---|" * (len(tab.columns) - 1))
    for p, r in tab.iterrows():
        lines.append(f"| {p} | {int(r.n)} | " + " | ".join(f"{100*r[c]:.0f}" for c in tab.columns[1:]) + " |")
    return lines + [""]


def report_tables(m, split):
    """Markdown tables for one split from a metrics frame (all-gold columns, then primary-only columns)."""
    g = m[m.split == split].sort_values("recall10", ascending=False)
    if g.empty:
        return []
    lines = [f"## {split} split, all in-corpus gold (n={int(g.n.iloc[0])})", "",
             "| method | Recall@10 | Hit@1 | Hit@10 | Hit@100 | MRR | primary Hit@1 | primary Hit@10 | primary MRR |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        lines.append(f"| {r.method.replace('|', ' + ')} | {fmt(r,'recall10')} | {fmt(r,'hit1')} | {fmt(r,'hit10')} | "
                     f"{fmt(r,'hit100')} | {fmt(r,'mrr')} | {fmt(r,'prim_hit1')} | {fmt(r,'prim_hit10')} | {fmt(r,'prim_mrr')} |")
    return lines + [""]
