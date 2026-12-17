"""The final paper's results table (every system), on the original queries and on the masked queries, dev and test.

Two query versions ("tiers"):
  orig    the v2 query as built (queries.parquet `query`: device name + Indications for Use + Device Description).
          Dense and sparse models use their saved query vectors, so this tier reproduces the paper's table.
  masked  the shared masked file (queries_masked.parquet `query`, mask_queries.py): device-name prefix removed and
          brand words of the subject and of its cited predicates replaced by [DEVICE]. Each model re-encodes these.
The corpus, candidates, labels and fusion settings are the same in both tiers. Nothing is retrained or re-tuned:
the fusion weights are the ones chosen on original-query dev (ensemble.FUSION["tuned"] and final_fusion.FINAL).

Systems (a system is skipped, with a note, when its embeddings or model folder is missing):
  pc_recency  product code, newest first (no text)        bm25      BM25 (bm25s, English stemmer, as run_baselines.py)
  tfidf       TF-IDF 1-2-grams (ensemble.TFIDF_ARGS)       bge, nomic_li, splade, f2llm, gemma   fine-tuned models
  zs_bge, zs_splade, zs_f2llm, zs_gemma   the same base models before fine-tuning (zeroshot_models.py, then embed.py)
  plain3      TF-IDF + F2LLM + SPLADE, plain RRF (k 60)    tuned3    same, k 10, weights 1.1 / 1 / 0.6
  final4      + EmbeddingGemma, k 10, weights TF-IDF 2.8 / F2LLM 1 / SPLADE 1.8 / Gemma 2.0
Gemini embedding-001 (and TF-IDF + Gemini) needs the Gemini API and is not rerun here. nomic_li is left out by default:
its MaxSim over every token of the 49k-document corpus takes many hours on a T4 (pass --systems ...,nomic_li to include it).

Metrics (%). Primary metrics use queries whose primary predicate is in the corpus:
  pH@1, pH@5, pH@10   the primary predicate is ranked in the top 1 / 5 / 10
  other company       the same, only for queries whose primary predicate was cleared for a different company than
                      the subject (applicant names from device-510k.json.zip, normalised as in masked_eval.py)
  R@10, H@1, MRR      any cited predicate, all queries: share of cited predicates in the top 10, whether the top
                      result is a cited predicate, reciprocal rank of the first cited predicate

Usage (from fdasearch/emb_designs; a GPU makes the masked encoding fast, everything else is CPU):
  python analysis/masked_table.py --data V2 --emb EMB --models MODELS --out OUT [--tiers orig,masked]
      [--splits dev,test] [--systems ...] [--limit 50] [--device cuda] [--tfidf-cache tfidf.pkl]
  V2      gs://BUCKET/v2/ (corpus, queries, queries_masked, device-510k.json.zip)
  EMB     gs://BUCKET/embeddings/<folder>/ for each model     MODELS  gs://BUCKET/models/<folder>/ (masked tier only)
Writes OUT/per_query_<split>.csv (primary rank per system and tier), OUT/summary.csv, OUT/table.md and OUT/table.tex.
Masked query vectors are cached in OUT/qrep/, so a rerun after a disconnect skips finished models.
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))   # repo root, for predx (masked_eval imports it)
import embed
import ensemble as EN
import evallib as E
from masked_eval import applicants

GEMMA = "embeddinggemma-300m-510k-ft"
MODELS = {"bge": "bge-base-primary-1ep", "nomic_li": "nomic-li-ft", "splade": "splade-v2-distill-ft",
          "f2llm": "f2llm-v2-0.6b-ft", "gemma": GEMMA,
          # zero-shot base models (analysis/zeroshot_models.py downloads them; embed.py makes their corpus vectors)
          "zs_bge": "zs-bge-base-en-v1.5", "zs_splade": "zs-splade-v2-distill", "zs_f2llm": "zs-f2llm-v2-0.6b",
          "zs_gemma": "zs-embeddinggemma-300m"}
ZERO = ["zs_bge", "zs_splade", "zs_f2llm", "zs_gemma"]
SINGLE = ["pc_recency", "bm25", "tfidf"] + ZERO + ["bge", "nomic_li", "splade", "f2llm", "gemma"]
FUSIONS = {"plain3": (["tfidf", "f2llm", "splade"], EN.RRF_K, None),
           "tuned3": (["tfidf", "f2llm", "splade"], EN.FUSION["tuned"]["rrf_k"], EN.FUSION["tuned"]["weights"]),
           "final4": (["tfidf", "f2llm", "splade", "gemma"], 10, {"tfidf": 2.8, "f2llm": 1.0, "splade": 1.8, "gemma": 2.0})}
LABEL = {"pc_recency": "Product code, newest first", "bm25": "BM25", "tfidf": "TF-IDF",
         "bge": "bge-base, fine-tuned", "nomic_li": "nomic-LI, fine-tuned", "splade": "SPLADE, fine-tuned",
         "f2llm": "F2LLM, fine-tuned", "gemma": "EmbeddingGemma, fine-tuned",
         "zs_bge": "bge-base, zero-shot", "zs_splade": "SPLADE, zero-shot", "zs_f2llm": "F2LLM, zero-shot",
         "zs_gemma": "EmbeddingGemma, zero-shot",
         "plain3": "TF-IDF + F2LLM + SPLADE, standard RRF", "tuned3": " tuned $k$ and weights",
         "final4": " + EmbeddingGemma, re-tuned (final system)"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fuse(tops, members, n, k, w):
    def fn(qi):
        s = np.zeros(n)
        for m in members:
            idx = tops[m][qi]; idx = idx[idx >= 0]
            s[idx] += float((w or {}).get(m, 1.0)) / (k + np.arange(1, len(idx) + 1))
        return s
    return fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--models")
    ap.add_argument("--out", required=True); ap.add_argument("--tiers", default="orig,masked")
    ap.add_argument("--splits", default="dev,test"); ap.add_argument("--systems", default=",".join([s for s in SINGLE if s != "nomic_li"] + list(FUSIONS)))
    ap.add_argument("--limit", type=int); ap.add_argument("--device"); ap.add_argument("--tfidf-cache")
    ap.add_argument("--batch", type=int, default=8)   # F2LLM is fp32 at up to 1,024 tokens; 32 does not fit a T4
    a = ap.parse_args()
    tiers, splits, want = a.tiers.split(","), a.splits.split(","), a.systems.split(",")
    os.makedirs(os.path.join(a.out, "qrep"), exist_ok=True)

    # members with embeddings present; the rest are skipped with a note
    need = set(want) | {m for f in want if f in FUSIONS for m in FUSIONS[f][0]}
    dense = [m for m in MODELS if m in need]
    have = [m for m in dense if os.path.exists(os.path.join(a.emb, MODELS[m], "DONE"))]
    for m in sorted(set(dense) - set(have)):
        log(f"SKIP {m}: no {a.emb}/{MODELS[m]}/DONE")
    ens = EN.Ensemble(a.data, a.emb, [MODELS[m] for m in have] + ["tfidf"], models=a.models, device=a.device,
                      tfidf_cache=a.tfidf_cache)
    if ens._tfidf is None:
        ens._fit_tfidf(a.tfidf_cache)
    corpus, n = ens.corpus, ens.n
    _, queries = E.load_v2(a.data)
    masked = pd.read_parquet(os.path.join(a.data, "queries_masked.parquet"), columns=["k", "query"]).set_index("k")["query"]
    app = applicants(a.data) or {}
    if not app:
        log("WARNING: no device-510k.json.zip in --data; the other-company columns will be empty")

    bm = None
    if "bm25" in need:
        import bm25s, Stemmer
        st = Stemmer.Stemmer("english"); bm = bm25s.BM25()
        bm.index(bm25s.tokenize(corpus.text.tolist(), stopwords="en", stemmer=st)); log("bm25: indexed")

    pcs = corpus.product_code.values; recency = 0.5 * np.arange(n) / n
    rows = []
    for split in splits:
        q = queries[queries.split == split].reset_index(drop=True)
        if a.limit:
            q = q.iloc[: a.limit].reset_index(drop=True)
        assert set(q.k) <= set(masked.index), f"queries_masked.parquet is missing {split} queries"
        n_need = int(q.n_candidates.max())
        per = q[["k", "primary"]].copy()
        per["other_company"] = [isinstance(p, str) and not (app.get(k, "") != "" and app.get(k) == app.get(p, ""))
                                for k, p in zip(q.k, q.primary)]
        for tier in tiers:
            texts = q["query"].tolist() if tier == "orig" else q.k.map(masked).tolist()
            tops, dfs = {}, {}
            for m in [s for s in SINGLE if s in need]:
                t0 = time.time()
                if m == "pc_recency":
                    fn = lambda qi: (pcs == q.product_code[qi]).astype(float) + recency
                elif m == "bm25":
                    qt = bm25s.tokenize(texts, stopwords="en", stemmer=st, return_ids=False)
                    empty = sum(not t for t in qt)
                    if empty:
                        log(f"[{split}/{tier}] bm25: {empty} queries have no words left after stop words; they score 0")
                    fn = lambda qi, qt=qt: bm.get_scores(qt[qi]) if qt[qi] else np.zeros(n)
                elif m == "tfidf":
                    fn = ens.score_fn("tfidf", ens.encode("tfidf", texts), n_need)
                elif m in have:
                    folder = MODELS[m]; r = ens.reps[folder]
                    if tier == "orig":
                        ids = json.load(open(os.path.join(r["dir"], f"queries_{split}_ids.json")))
                        rep = embed.load_rep(r["dir"], f"queries_{split}", r["kind"])
                        pos = {k: i for i, k in enumerate(ids)}
                        assert set(q.k) <= set(pos), f"{folder}: saved {split} query vectors miss queries"
                        rep = EN._rows(rep, 0, len(q)) if [pos[k] for k in q.k] == list(range(len(q))) else None
                        assert rep is not None, f"{folder}: saved {split} query rows are not in queries.parquet order"
                    else:
                        d = os.path.join(a.out, "qrep", f"{m}_{split}_{tier}" + (f"_lim{a.limit}" if a.limit else ""))
                        if embed.have_rep(d, "q", r["kind"]) and os.path.exists(os.path.join(d, "DONE")):
                            rep = embed.load_rep(d, "q", r["kind"])
                        else:
                            os.makedirs(d, exist_ok=True)
                            rep = ens.encoder(folder).encode(texts, "query", batch=a.batch)
                            embed.save_rep(d, "q", rep); open(os.path.join(d, "DONE"), "w").close()
                            ens._encoders.pop(folder, None)          # free GPU memory before the next model
                            import gc, torch; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    fn = ens.score_fn(folder, rep, n_need)
                else:
                    continue
                dfs[m], tops[m] = E.evaluate(fn, corpus, q, m)
                log(f"[{split}/{tier}] {m} in {time.time() - t0:.0f}s: "
                    f"pH@10 {100 * dfs[m].prim_hit10.dropna().mean():.2f}")
            for f in want:
                if f in FUSIONS:
                    mem, k, w = FUSIONS[f]
                    if all(m in tops for m in mem):
                        dfs[f], _ = E.evaluate(fuse(tops, mem, n, k, w), corpus, q, f)
                        log(f"[{split}/{tier}] {f}: pH@10 {100 * dfs[f].prim_hit10.dropna().mean():.2f}")
            for s, df in dfs.items():
                if s not in want:
                    continue
                rank = (1 / df.prim_mrr).round()
                per[f"{tier}:{s}"] = rank.values
                wp = df.prim_mrr.notna().values; oc = wp & per.other_company.values
                rec = dict(split=split, tier=tier, system=s, n=len(df), n_prim=int(wp.sum()), n_other=int(oc.sum()))
                for kk in (1, 5, 10):
                    rec[f"pH@{kk}"] = 100 * (rank[wp] <= kk).mean()
                    rec[f"oc_pH@{kk}"] = 100 * (rank[oc] <= kk).mean() if oc.any() else np.nan
                rec.update({"R@10": 100 * df.recall10.mean(), "H@1": 100 * df.hit1.mean(), "MRR": 100 * df.mrr.mean()})
                rows.append(rec)
        per.to_csv(os.path.join(a.out, f"per_query_{split}.csv"), index=False)
        pd.DataFrame(rows).round(2).to_csv(os.path.join(a.out, "summary.csv"), index=False)

    S = pd.DataFrame(rows)
    S.round(2).to_csv(os.path.join(a.out, "summary.csv"), index=False)
    write_tables(S, a.out)


def write_tables(S, out):
    order = [s for s in SINGLE + list(FUSIONS) if s in set(S.system)]
    P = S.set_index(["system", "split", "tier"])
    get = lambda s, sp, t, c: P[c].get((s, sp, t), np.nan)
    f = lambda v: "" if pd.isna(v) else f"{v:.1f}"
    cols = [("dev", "pH@10"), ("test", "pH@10"), ("dev", "oc_pH@10"), ("test", "oc_pH@10"),
            ("test", "pH@1"), ("test", "pH@5"), ("test", "R@10"), ("test", "H@1"), ("test", "MRR")]
    NAME = {"oc_pH@10": "pH@10, other company"}
    md = ["| System | " + " | ".join(f"{sp} {NAME.get(c, c)}" for sp, c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for t in ("orig", "masked"):
        if t not in set(S.tier):
            continue
        md.append(f"| **{t} queries** |" + " |" * len(cols))
        for s in order:
            md.append(f"| {LABEL[s].replace(chr(8195), '').replace('$', '')} | "
                      + " | ".join(f(get(s, sp, t, c)) for sp, c in cols) + " |")
    open(os.path.join(out, "table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    # LaTeX: the paper's layout, masked numbers with the original ones beside them for pH@10
    tier = "masked" if "masked" in set(S.tier) else "orig"
    tex = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
           r" & \multicolumn{2}{c}{pH@10} & \multicolumn{2}{c}{pH@10, other company} & \multicolumn{4}{c}{Test} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-9}",
           r"System & Dev & Test & Dev & Test & pH@1 & pH@5 & R@10 & MRR \\", r"\midrule"]
    groups = [[s for s in ("pc_recency", "bm25", "tfidf") if s in order], [s for s in ZERO if s in order],
              [s for s in ("bge", "nomic_li", "splade", "f2llm", "gemma") if s in order],
              [s for s in FUSIONS if s in order]]
    tc = [("dev", "pH@10"), ("test", "pH@10"), ("dev", "oc_pH@10"), ("test", "oc_pH@10"),
          ("test", "pH@1"), ("test", "pH@5"), ("test", "R@10"), ("test", "MRR")]
    for gi, g in enumerate([g for g in groups if g]):
        if gi:
            tex.append(r"\midrule")
        for s in g:
            tex.append(LABEL[s].replace(" ", r"\quad ") + " & " + " & ".join(f(get(s, sp, tier, c)) for sp, c in tc) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "table.tex"), "w").write("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
