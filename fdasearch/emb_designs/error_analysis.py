"""Dev error analysis on the shared masked queries (TESTS.md test 3): where does TF-IDF win, where does the fine-tuned
model win, and where do both fail?

Two steps, so the slow part runs once:

  ranks    encode the masked dev queries with every ensemble member, score them exactly as masked_eval.py does, and save
           each query's rank of its primary predicate per method (1..100; 101 = not in the top 100) to ranks_dev_masked.csv,
           with the facts used to explain errors (same company, same product code, query length...).
  buckets  read that file and put each dev query with a primary into one of four buckets for a pair of methods:
           both hit@10 / only A / only B / both miss. Prints counts (all queries and predicate from another company), a
           profile of each bucket, and a few random examples per bucket to buckets_<A>_vs_<B>.md.

Another model (e.g. a new fine-tuned EmbeddingGemma) can be added without re-running step 1: give it a CSV with columns
k, rank (same dev queries, same masked text) via --extra gemma=path.csv and compare with --a tfidf --b gemma.

Usage (from fdasearch/emb_designs):
  python error_analysis.py ranks   --data V2 --emb EMB --models MODELS --out OUT [--masked V2/queries_masked.parquet]
  python error_analysis.py buckets --out OUT [--a tfidf --b f2llm] [--extra name=csv ...] [--examples 5]
"""
import argparse, os, re, sys

import numpy as np
import pandas as pd

MISS = 101   # rank stored when the primary is not in a method's top 100


# ----------------------------------------------------------------------------------------------------------- step 1
def cmd_ranks(a):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))   # repo root, for predx
    import evallib as E
    import ensemble as EN
    from masked_eval import applicants

    os.makedirs(a.out, exist_ok=True)
    fz = EN.FUSION["tuned"]
    ens = EN.Ensemble(a.data, a.emb, models=a.models, device=a.device, rrf_k=fz["rrf_k"], weights=fz["weights"])
    _, queries = E.load_v2(a.data)
    dev = queries[queries.split == "dev"].reset_index(drop=True)
    masked = pd.read_parquet(a.masked or os.path.join(a.data, "queries_masked.parquet"), columns=["k", "query", "query_orig"])
    masked = masked.set_index("k")
    missing = set(dev.k) - set(masked.index)
    if missing:
        raise ValueError(f"{len(missing)} dev queries are not in the masked file")
    dev["query"] = dev.k.map(masked["query"])
    if a.limit:
        dev = dev.iloc[: a.limit].reset_index(drop=True)

    n_need = int(dev.n_candidates.max())
    tops, ranks = {}, {}
    for m in ens.members:
        rep = ens.encode(m, dev["query"].tolist())
        _, tops[m] = E.evaluate(ens.score_fn(m, rep, n_need), ens.corpus, dev, m)
        print(f"{m} done", flush=True)
    _, tops["ensemble"] = E.evaluate(ens.rrf_fn({m: tops[m] for m in ens.members}), ens.corpus, dev, "ensemble")

    c = ens.corpus
    name_of, pc_of = dict(zip(c.k, c.device_name.fillna(""))), dict(zip(c.k, c.product_code))
    out = pd.DataFrame({"k": dev.k, "primary": dev.primary, "product_code": dev.product_code,
                        "n_candidates": dev.n_candidates, "n_same_code_candidates": dev.n_same_code_candidates,
                        "n_cited": dev.positives.str.len()})
    out["primary_product_code"] = out.primary.map(pc_of)
    out["same_product_code"] = out.product_code == out.primary_product_code
    app = applicants(a.data)
    if app is None:
        raise FileNotFoundError(f"{a.data}/device-510k.json.zip is needed for the company split")
    out["applicant"] = [app.get(k, "") for k in out.k]
    out["primary_applicant"] = [app.get(p, "") if isinstance(p, str) else "" for p in out.primary]
    # same rule as masked_eval.py's same_applicant (unknown applicant counts as another company)
    out["other_company"] = [isinstance(p, str) and not (x != "" and x == y)
                            for p, x, y in zip(out.primary, out.applicant, out.primary_applicant)]
    out["device_name"] = out.k.map(name_of)
    out["primary_name"] = out.primary.map(name_of)
    out["query_start"] = dev["query"].str.slice(0, 300)
    out["primary_text_start"] = out.primary.map(dict(zip(c.k, c.text.str.slice(0, 300))))
    out["query_words"] = dev["query"].str.split().str.len()
    out["masked_words"] = dev["query"].str.count(r"\[DEVICE\]")
    for meth, top in tops.items():
        out[f"rank_{meth}"] = [MISS if not isinstance(p, str) else
                               next((i + 1 for i, j in enumerate(top[qi]) if j == ens.kidx[p]), MISS)
                               for qi, p in enumerate(dev.primary)]
        first = top[:, 0]
        out[f"top1_{meth}"] = c.k.values[first]
        out[f"top1_{meth}_same_code"] = c.product_code.values[first] == dev.product_code.values
    path = os.path.join(a.out, "ranks_dev_masked.csv")
    out.to_csv(path, index=False)
    print(f"wrote {path}: {len(out)} dev queries, {out.primary.notna().sum()} with a primary")
    print({m: round(100 * (out.loc[out.primary.notna(), f"rank_{m}"] <= 10).mean(), 1) for m in tops},
          "(primary Hit@10, masked; should match TESTS.md test 2b)")


# ----------------------------------------------------------------------------------------------------------- step 2
BUCKETS = ["both hit", "only {a}", "only {b}", "both miss"]


def md_table(df):
    rows = [list(map(str, df.columns))] + [[str(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])] +
                     ["| " + " | ".join(r) + " |" for r in rows[1:]])


def bucket_of(ra, rb, k=10):
    return np.select([(ra <= k) & (rb <= k), (ra <= k) & (rb > k), (ra > k) & (rb <= k)], [0, 1, 2], 3)


def cmd_buckets(a):
    d = pd.read_csv(os.path.join(a.out, "ranks_dev_masked.csv"))
    for spec in a.extra or []:
        name, path = spec.split("=", 1)
        x = pd.read_csv(path)[["k", "rank"]].rename(columns={"rank": f"rank_{name}"})
        d = d.merge(x, on="k", how="left")
        if d[f"rank_{name}"].isna().any():
            raise ValueError(f"{path}: missing ranks for {d[f'rank_{name}'].isna().sum()} dev queries")
    d = d[d.primary.notna()].reset_index(drop=True)
    ra, rb = d[f"rank_{a.a}"], d[f"rank_{a.b}"]
    names = [b.format(a=a.a, b=a.b) for b in BUCKETS]
    d["bucket"] = pd.Categorical([names[i] for i in bucket_of(ra, rb)], names)

    lines = [f"# Dev error analysis, masked queries: {a.a} vs {a.b}", "",
             f"Dev queries with a primary predicate. Hit = primary in the top 10.", ""]
    # counts
    tab = []
    for sname, g in [("All dev queries with a primary", d), ("Predicate from another company", d[d.other_company])]:
        cnt = g.bucket.value_counts().reindex(names)
        tab.append({"subset": f"{sname} (n={len(g)})",
                    **{n: f"{c} ({100 * c / len(g):.1f}%)" for n, c in cnt.items()}})
    lines += [md_table(pd.DataFrame(tab)), ""]

    # profile of each bucket (predicate from another company only: the headline subset)
    g = d[d.other_company]
    prof = g.groupby("bucket", observed=False).agg(
        n=("k", "size"),
        same_product_code=("same_product_code", "mean"),
        median_same_code_pool=("n_same_code_candidates", "median"),
        median_query_words=("query_words", "median"),
        cites_several=("n_cited", lambda s: (s > 1).mean()),
        **{f"{m}_top1_same_code": (f"top1_{m}_same_code", "mean") for m in (a.a, a.b) if f"top1_{m}_same_code" in g},
        median_rank_ensemble=("rank_ensemble", "median"),
    )
    for col in prof.columns:
        if col not in ("n",) and not col.startswith("median"):
            prof[col] = (100 * prof[col]).round(0)
    lines += ["## Bucket profile (predicate from another company)", "",
              "Shares in %. same_product_code: primary has the subject's product code. median_same_code_pool: earlier "
              "devices under the subject's code. cites_several: subject cites more than one predicate. "
              "*_top1_same_code: that method's first result has the subject's product code.", "",
              md_table(prof.reset_index()), ""]

    # examples
    rng = np.random.default_rng(a.seed)
    lines += ["## Examples (random, predicate from another company)", ""]
    for b in names:
        sub = g[g.bucket == b]
        pick = sub.iloc[rng.permutation(len(sub))[: a.examples]]
        lines += [f"### {b} ({len(sub)})", ""]
        for r in pick.itertuples():
            lines.append(f"- {r.k} {r.device_name!r} [{r.product_code}] -> primary {r.primary} {r.primary_name!r} "
                         f"[{r.primary_product_code}]; rank {a.a} {getattr(r, 'rank_' + a.a)}, {a.b} "
                         f"{getattr(r, 'rank_' + a.b)}" + ("" if "ensemble" in (a.a, a.b) else f", ensemble {r.rank_ensemble}"))
            lines.append(f"  - query: {str(r.query_start)[:200]}...")
            lines.append(f"  - primary: {str(r.primary_text_start)[:200]}...")
        lines.append("")
    path = os.path.join(a.out, f"buckets_{a.a}_vs_{a.b}.md")
    open(path, "w").write("\n".join(lines))
    print("\n".join(lines[:8 + len(tab)]))
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("ranks")
    r.add_argument("--data", required=True); r.add_argument("--emb", required=True); r.add_argument("--models", required=True)
    r.add_argument("--masked"); r.add_argument("--out", default="out_errors"); r.add_argument("--device")
    r.add_argument("--limit", type=int)
    b = sp.add_parser("buckets")
    b.add_argument("--out", default="out_errors"); b.add_argument("--a", default="tfidf"); b.add_argument("--b", default="f2llm")
    b.add_argument("--extra", nargs="*"); b.add_argument("--examples", type=int, default=5); b.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cmd_ranks(a) if a.cmd == "ranks" else cmd_buckets(a)


if __name__ == "__main__":
    main()
