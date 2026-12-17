"""Zero-shot (untuned) bge-base, SPLADE and F2LLM on the brand-masked dev and test queries: the TBD rows of Table 2.

  python masked_zs_eval.py --data V2 --emb EMB --base BASE --out OUT [--split dev|test] [--models bge,splade,f2llm]

BASE holds the untuned models: bge-base-en-v1.5 (BAAI, sentence-transformers), opensearch-neural-sparse-encoding-v2-distill,
F2LLM-v2-0.6B (runs/emb-designs/staging/models/). EMB holds saved zero-shot vectors where they exist (zs-bge-base-en-v1.5,
zs-splade-v2-distill: corpus and unmasked queries, made by Julianna on CPU, 2026-12-15); F2LLM's corpus is encoded here.

Same contract as masked_test_eval.py (evallib.evaluate, primary ranks, the same applicant rule and summary columns).
Gates before the masked pass is trusted:
  * saved vectors: the unmasked dev pass reproduces the dev check in the embeddings' manifest (bge 0.6775, SPLADE 0.7233);
  * encoders: a fresh encoding of 200 unmasked queries matches the saved vectors (cosine >= 0.999);
  * F2LLM (no saved vectors): the unmasked pass reproduces the training run's zero-shot record (task instruction):
    dev 0.6841, test 0.6657, within --gate-tol.
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import evallib as E
import embed
from masked_test_eval import other_company, unknown_applicant, primary_ranks, summarize, log

SPECS = {
    "bge":    dict(kind="st", base="bge-base-en-v1.5", emb="zs-bge-base-en-v1.5", max_len=512),
    "splade": dict(kind="splade", base="opensearch-neural-sparse-encoding-v2-distill", emb="zs-splade-v2-distill",
                   max_len=512, kw={"chunk": False}),
    "f2llm":  dict(kind="f2llm", base="F2LLM-v2-0.6B", emb=None, max_len=1024, kw={"prompt": "task"},
                   expected={"dev": 0.6841, "test": 0.6657}),
}


class Enc:
    """Untuned encoder with the settings the saved zero-shot vectors (or the training run's zero-shot record) used."""
    def __init__(self, spec, path, device):
        self.kind = spec["kind"]
        if self.kind == "st":
            self.m = embed.STDense(path, device, spec["max_len"])
        else:
            import designs as Dz
            self.m = Dz.build(self.kind, path, spec["max_len"], device, **spec.get("kw", {}))

    def encode(self, texts, side):
        if self.kind == "st":
            return self.m.encode(texts, side, batch=64)
        return self.m.encode(texts, "doc" if side == "doc" else "query", batch=32 if self.kind == "f2llm" else 64)


def as_dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def min_cos(a, b):
    a, b = as_dense(a), as_dense(b)
    return float(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)).min())


def score_fn(kind, Q, D, n_need, device, chunk=256):
    cache = {}
    k = "splade" if kind == "splade" else "dense"
    def fn(qi):
        lo = qi - qi % chunk
        if lo not in cache:
            cache.clear()
            part = Q[lo:lo + chunk]
            cache[lo] = embed.scores(k, part, D, n_need, None, device)
        return cache[lo][qi - lo]
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--models", default="bge,splade,f2llm"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache", default="", help="folder to keep encoded corpora between the dev and test runs")
    ap.add_argument("--gate-tol", type=float, default=0.003); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    checks = {}

    corpus, queries = E.load_v2(a.data)
    q = queries[queries.split == a.split].reset_index(drop=True)
    mq = pd.read_parquet(os.path.join(a.data, "queries_masked.parquet")).set_index("k")
    assert set(q.k) <= set(mq.index), "masked file is missing queries"
    q["query_masked"] = q.k.map(mq["query"])
    from masked_eval import applicants
    app = applicants(a.data); assert app, "no applicant names in --data (device-510k.json.zip or corpus.parquet)"
    q["other_company"] = other_company(q.k, q.primary, app)
    checks["n"] = int(len(q)); checks["n_primary"] = int(q.primary.notna().sum())
    checks["unknown_applicant"] = int(np.sum(unknown_applicant(q.k[q.primary.notna()], q.primary[q.primary.notna()], app)))
    if a.limit:
        q = q.iloc[: a.limit].reset_index(drop=True)
    kidx = {k: i for i, k in enumerate(corpus.k)}
    n_need = int(q.n_candidates.max())
    per_query = q[["k", "primary", "other_company"]].copy()
    names = a.models.split(",")

    for name in names:
        sp = SPECS[name]; t0 = time.time()
        enc = Enc(sp, os.path.join(a.base, sp["base"]), a.device)
        if sp["emb"]:
            d = os.path.join(a.emb, sp["emb"]); man = json.load(open(os.path.join(d, "manifest.json")))
            assert json.load(open(os.path.join(d, "corpus_ids.json"))) == corpus.k.tolist(), f"{name}: corpus rows differ"
            D = embed.load_rep(d, "corpus", man["kind"])
            ids = json.load(open(os.path.join(d, f"queries_{a.split}_ids.json")))
            assert ids == queries[queries.split == a.split].k.tolist(), f"{name}: query rows differ"
            Qo = embed.load_rep(d, f"queries_{a.split}", man["kind"])
            if a.limit:
                Qo = Qo[: a.limit]
            n = min(200, len(q))
            c = min_cos(enc.encode(q["query"].tolist()[:n], "query"), Qo[:n])
            checks[f"{name}_encoder_parity_min_cosine"] = c
            log(f"{name}: fresh vs saved unmasked query vectors on {n} queries, min cosine {c:.5f}")
            assert c >= 0.999, f"{name}: encoder does not reproduce the saved query vectors"
            expected = man["dev_check"]["dev"]["prim_hit10"] if a.split == "dev" else None
        else:
            cache = os.path.join(a.cache, f"{name}_corpus.npy") if a.cache else ""
            if cache and os.path.exists(cache):
                D = np.load(cache); log(f"{name}: corpus vectors from {cache}")
            else:
                log(f"{name}: encoding the corpus ({len(corpus)} documents)")
                D = enc.encode(corpus.text.tolist(), "doc")
                if cache:
                    os.makedirs(a.cache, exist_ok=True); np.save(cache, D)
            Qo = enc.encode(q["query"].tolist(), "query")
            expected = sp["expected"][a.split]
        log(f"{name}: corpus ready ({time.time() - t0:.0f}s)")
        for ps, Q in (("orig", Qo), ("masked", enc.encode(q.query_masked.tolist(), "query"))):
            df, top = E.evaluate(score_fn(sp["kind"], Q, D, n_need, a.device), corpus, q, f"{ps}:{name}")
            per_query[f"{ps}:{name}"] = primary_ranks(top, q.primary, kidx)
            for c in ("recall10", "hit1", "mrr"):
                per_query[f"{ps}:{name}:{c}"] = df[c].values
            got = float(df.prim_hit10.mean())
            log(f"[{ps}] {name} zero-shot: primary Hit@10 {got:.4f} ({time.time() - t0:.0f}s)")
            if ps == "orig":
                checks[f"{name}_orig_gate"] = {"got": round(got, 4), "expected": expected}
                if expected is not None and abs(got - expected) > a.gate_tol and not a.limit:
                    json.dump(checks, open(os.path.join(a.out, f"checks_zs_{a.split}.json"), "w"), indent=1)
                    raise SystemExit(f"GATE: {name} unmasked {a.split} {got:.4f} vs expected {expected}")
        del enc, D
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass

    per_query.to_csv(os.path.join(a.out, f"per_query_zs_{a.split}.csv"), index=False)
    res = summarize(per_query, names, ["orig", "masked"])
    res.to_csv(os.path.join(a.out, f"summary_zs_{a.split}.csv"), index=False)
    json.dump(checks, open(os.path.join(a.out, f"checks_zs_{a.split}.json"), "w"), indent=1)
    print(res[["pass", "system", "n", "hit1", "hit5", "hit10", "hit10_other_company", "r10", "h1_any", "mrr_any"]].to_string(index=False))


if __name__ == "__main__":
    main()
