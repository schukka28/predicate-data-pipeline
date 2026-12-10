"""ensemble.py against the runner's numbers and against itself (CPU).

Usage: INF=DIR FIX=DIR python tests/test_ensemble.py
  INF: v2/ (corpus, queries), emb/ (f2llm-v2-0.6b-ft, splade-v2-distill-ft from gs://BUCKET/embeddings/),
       models_dir/ (the same two models from gs://BUCKET/models/), results/ (metrics.csv and selection_ensemble.json of
       run 20261207-170325), tfidf.pkl (optional cache)
  FIX: the 800-document fixture (fxs/bundle) and FIX_EMB, the embeddings published by tests/sim_embed.sh cpu
       (bge-base-primary-1ep, nomic-li-ft-sim1)
Checks
  1. eval: TF-IDF and F2LLM equal the run's metrics.csv exactly on dev and test (same files, same code); the ensemble
     within 0.003 (the SPLADE embeddings were made on CPU in fp32, the run's on GPU in bf16)
  2. search with the saved query vectors ranks exactly as eval (candidates by date, the subject excluded, RRF ties)
  3. search encoding the query texts itself (models on CPU) reproduces the saved query vectors and the rankings
  4. nomic_li: chunked scoring equals the one-shot matrix; a model whose settings differ from its embeddings is refused
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import embed
import ensemble as EN
import evallib as E

INF, FIX, FIX_EMB = os.environ["INF"], os.environ["FIX"], os.environ["FIX_EMB"]


def test_eval_and_search():
    sel = json.load(open(f"{INF}/results/selection_ensemble.json"))["members"]
    assert sel == ["tfidf", "f2llm", "splade"], sel
    ens = EN.Ensemble(f"{INF}/v2", f"{INF}/emb", sel, f"{INF}/models_dir", "cpu", f"{INF}/tfidf.pkl")
    ref = pd.read_csv(f"{INF}/results/metrics.csv").set_index(["method", "split"])
    names = {"tfidf": "tfidf", "f2llm": "emb:models/f2llm-v2-0.6b-ft", "splade": "splade:models/splade-v2-distill-ft",
             "ensemble:rrf:tfidf|f2llm|splade": "ensemble:rrf:tfidf|f2llm|splade"}
    cols = ["prim_hit10", "recall10", "hit1", "hit10", "mrr", "prim_hit1", "prim_mrr"]
    _, queries = E.load_v2(f"{INF}/v2")
    for split in ("dev", "test"):
        s, tops = ens.evaluate(split, queries)
        for _, row in s.iterrows():
            d = max(abs(row[c] - ref.loc[(names[row.method], split), c]) for c in cols)
            tol = 0 if row.method in ("tfidf", "f2llm") else 0.003   # SPLADE embeddings: CPU fp32, not GPU bf16
            print(f"  eval {split} {row.method}: primary Hit@10 {row.prim_hit10:.4f}, max |diff| vs run {d:.4f} (tol {tol})")
            assert d <= tol + 1e-9, (split, row.method, d)
        if split != "dev":
            continue
        # 2. search with the saved query vectors = eval's ensemble ranking, for 200 dev queries
        q = queries[queries.split == "dev"].reset_index(drop=True)
        _, etop = E.evaluate(E.rrf_scores_fn([tops[m] for m in sel], ens.n), ens.corpus, q, "ens")
        pick = np.linspace(0, len(q) - 1, 200).astype(int)
        qreps = {"tfidf": ens.encode("tfidf", q["query"].iloc[pick].tolist()),
                 "f2llm": embed.load_rep(ens.reps["f2llm"]["dir"], "queries_dev", "f2llm")[pick],
                 "splade": embed.load_rep(ens.reps["splade"]["dir"], "queries_dev", "splade")[pick]}
        res = ens.search(q["query"].iloc[pick].tolist(), before=q.date.iloc[pick].tolist(),
                         exclude=[[k] for k in q.k.iloc[pick]], k=10, qreps=qreps)
        for i, r in zip(pick, res):
            assert [x["k"] for x in r] == ens.corpus.k.values[etop[i][:10]].tolist(), i
            assert all(x["date"] < q.date.iat[i] for x in r) and q.k.iat[i] not in {x["k"] for x in r}
        print(f"  search with saved query vectors = eval ranking (top 10) for {len(pick)} dev queries; "
              "all results cleared before the subject, subject excluded")

        # 3. the encoders themselves (CPU fp32; the saved F2LLM queries were encoded on GPU in bf16)
        few = pick[:12]; texts = q["query"].iloc[few].tolist()
        f = ens.encode("f2llm", texts); fs = qreps["f2llm"][:12]
        cos = (f * fs).sum(1) / np.linalg.norm(f, axis=1) / np.linalg.norm(fs, axis=1)
        sp_ = ens.encode("splade", texts); sd = abs(sp_ - qreps["splade"][:12]).max()
        print(f"  encoders on CPU vs saved query vectors: f2llm cosine min {cos.min():.5f}; splade max |diff| {sd:.2e}")
        assert cos.min() > 0.999 and sd < 1e-4
        enc = ens.search(texts, before=q.date.iloc[few].tolist(), exclude=[[k] for k in q.k.iloc[few]], k=10)
        same = [len({x["k"] for x in a} & {x["k"] for x in b}) for a, b in zip(enc, res[:12])]
        top1 = sum(a[0]["k"] == b[0]["k"] for a, b in zip(enc, res[:12]))
        print(f"  search encoding the texts: top-10 overlap with the saved-vector ranking {same}; same top 1 in {top1}/12")
        assert min(same) >= 8 and top1 >= 10


def test_nomic_and_refusal():
    ens = EN.Ensemble(f"{FIX}", FIX_EMB, ["nomic-li-ft-sim1", "bge-base-primary-1ep"], f"{INF}/models_dir", "cpu")
    _, queries = E.load_v2(FIX)
    r = ens.reps["nomic-li-ft-sim1"]
    keep = set(json.load(open(os.path.join(r["dir"], "queries_dev_ids.json"))))   # the queries inside the 800 documents
    queries = queries[(queries.split == "dev") & queries.k.isin(keep)]
    q = queries.reset_index(drop=True); assert len(q) == len(keep) > 7
    rep = embed.load_rep(r["dir"], "queries_dev", "nomic_li"); n_need = int(q.n_candidates.max())
    full = embed.scores("nomic_li", rep, r["D"], n_need, r["settings"]["w"], "cpu")
    fn = ens.score_fn("nomic-li-ft-sim1", rep, n_need, chunk=7)
    assert all(np.array_equal(fn(i), full[i]) for i in range(len(q)))
    s, _ = ens.evaluate("dev", queries)
    man = json.load(open(os.path.join(r["dir"], "manifest.json")))["dev_check"]["dev"]
    assert abs(s.prim_hit10.iloc[0] - man["prim_hit10"]) < 1e-9 and abs(s.recall10.iloc[0] - man["recall10"]) < 1e-9
    print(f"  nomic_li: chunked MaxSim scores (chunk 7) = one-shot matrix; eval = embed.py's dev check "
          f"({man['prim_hit10']:.4f}); fused with bge: {s.prim_hit10.iloc[-1]:.4f}")
    try:   # these fixture embeddings were made at max_len 128; the real model folder says 1024
        ens.encoder("nomic-li-ft-sim1")
    except FileNotFoundError:
        pass
    os.makedirs(f"{INF}/models_mismatch", exist_ok=True)
    link = f"{INF}/models_mismatch/nomic-li-ft-sim1"
    if not os.path.islink(link):
        os.symlink(os.path.realpath(f"{INF}/models_dir/nomic-li-ft"), link)
    ens.models = f"{INF}/models_mismatch"
    try:
        ens.encoder("nomic-li-ft-sim1"); raise AssertionError("mismatched settings were accepted")
    except ValueError as e:
        assert "max_len" in str(e), e
        print(f"  refused a model whose settings differ from its embeddings: {str(e)[:110]}")


if __name__ == "__main__":
    for t in (test_eval_and_search, test_nomic_and_refusal):
        print(t.__name__); t()
    print("ALL ENSEMBLE TESTS PASSED")
