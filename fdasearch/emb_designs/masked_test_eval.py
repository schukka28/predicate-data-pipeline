"""Score F2LLM-ft, SPLADE-ft, TF-IDF, EmbeddingGemma-ft and every RRF ensemble on the brand-masked TEST queries.

  python masked_test_eval.py --data V2 --emb EMB --models MODELS --out OUT [--applicants DIR_WITH_device-510k.json.zip]

Queries: v2 test split, text from V2/queries_masked.parquet (mask_queries.py, TESTS.md test 2b). Corpus, candidates
(devices cleared strictly before the subject, the subject itself excluded) and labels are unchanged.

Two passes, same code:
  orig    the unmasked test queries, from the saved query vectors. A gate: every system must reproduce the test primary
          Hit@10 recorded for the paper (analysis/results/paper/systems.csv, final_fusion.json) within --gate-tol, or the
          run stops before the masked pass is trusted.
  masked  TF-IDF, F2LLM-ft and SPLADE-ft encode the masked text here with the published fine-tuned models;
          EmbeddingGemma-ft uses its saved masked query vectors (queries_test_masked.npy), checked against a fresh
          encoding of --gemma-check queries with the same model (cosine >= 0.999).

Systems: the four members alone, and RRF over their top-100 lists:
  plain3  TF-IDF + F2LLM + SPLADE, k 60, equal weights
  tuned3  TF-IDF + F2LLM + SPLADE, k 10, weights 1.1 / 1 / 0.6           (chosen on dev)
  plain4  TF-IDF + F2LLM + SPLADE + Gemma, k 60, equal weights
  final4  TF-IDF + F2LLM + SPLADE + Gemma, k 10, weights 2.8 / 1 / 1.8 / 2.0   (the final system, chosen on dev)

Reported (queries with a primary predicate): primary Hit@1, Hit@5, Hit@10 with 95% bootstrap intervals, and primary
Hit@10 where the primary predicate's applicant differs from the subject's (masked_eval.applicants normalisation).
Writes OUT/summary_test.csv, OUT/per_query_test.csv (primary rank per system and pass), OUT/checks.json.
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))   # repo root, for predx (masked_eval imports it)
import ensemble as EN
import evallib as E
import embed

GEMMA = "embeddinggemma-300m-510k-ft"
MEMBERS = ["tfidf", "f2llm", "splade", "gemma"]
SYSTEMS = {
    "plain3": (["tfidf", "f2llm", "splade"], 60, None),
    "tuned3": (["tfidf", "f2llm", "splade"], 10, {"tfidf": 1.1, "f2llm": 1.0, "splade": 0.6}),
    "plain4": (["tfidf", "f2llm", "splade", "gemma"], 60, None),
    "final4": (["tfidf", "f2llm", "splade", "gemma"], 10, {"tfidf": 2.8, "f2llm": 1.0, "splade": 1.8, "gemma": 2.0}),
}
# test primary Hit@10 recorded for the paper (unmasked); plain4 had no recorded test number
EXPECTED_ORIG = {"test": {"tfidf": 0.7619, "f2llm": 0.7652, "splade": 0.7568, "gemma": 0.7770,
                          "plain3": 0.8051, "tuned3": 0.8135, "final4": 0.8193},
                 "dev": {"tfidf": 0.7607, "f2llm": 0.7720, "splade": 0.7678, "gemma": 0.7832,
                         "plain3": 0.8082, "tuned3": 0.8273, "final4": 0.8348}}
MISS = 101


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fuse(tops, members, n, k, w):
    e = EN.Ensemble.__new__(EN.Ensemble); e.members, e.n = members, n
    e.rrf_k, e.weights = float(k), {m: float((w or {}).get(m, 1.0)) for m in members}
    return e.rrf_fn(tops)


def primary_ranks(top, primaries, kidx):
    """Rank (1..100) of each query's primary in a top-100 array; MISS if absent; NaN if no primary."""
    out = np.full(len(primaries), np.nan)
    for qi, p in enumerate(primaries):
        if isinstance(p, str):
            hit = np.flatnonzero(top[qi] == kidx[p])
            out[qi] = hit[0] + 1 if len(hit) else MISS
    return out


def boot(x, n=1000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def other_company(keys, primaries, app):
    """Same rule as masked_eval.py / gemma_ranks.py (TESTS.md test 2b): 'another company' unless the subject's applicant
    is known and equals the primary's (normalised). An unknown applicant therefore counts as another company."""
    return [not (app.get(k, "") != "" and app.get(k) == app.get(p, "")) for k, p in zip(keys, primaries)]


def unknown_applicant(keys, primaries, app):
    return [not app.get(k, "") or not app.get(p, "") for k, p in zip(keys, primaries)]


def summarize(per_query, systems, passes):
    d = per_query[per_query.primary.notna()]
    oc = d[d.other_company.astype(bool)]
    rows = []
    for ps in passes:
        for s in systems:
            r = d[f"{ps}:{s}"].values; ro = oc[f"{ps}:{s}"].values
            row = dict(pass_=ps, system=s, n=len(r), n_other_company=len(ro))
            for c in (1, 5, 10):
                h = (r <= c).astype(float); row[f"hit{c}"] = 100 * h.mean()
                lo, hi = boot(h); row[f"hit{c}_lo"], row[f"hit{c}_hi"] = 100 * lo, 100 * hi
            h = (ro <= 10).astype(float); row["hit10_other_company"] = 100 * h.mean()
            lo, hi = boot(h); row["hit10_other_company_lo"], row["hit10_other_company_hi"] = 100 * lo, 100 * hi
            for c, name in (("recall10", "r10"), ("hit1", "h1_any"), ("mrr", "mrr_any")):   # any cited predicate, all queries
                row[name] = 100 * per_query[f"{ps}:{s}:{c}"].mean()
            row["n_all"] = len(per_query)
            rows.append(row)
    return pd.DataFrame(rows).rename(columns={"pass_": "pass"}).round(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--masked"); ap.add_argument("--applicants")
    ap.add_argument("--device"); ap.add_argument("--tfidf-cache")
    ap.add_argument("--gate-tol", type=float, default=0.001); ap.add_argument("--gemma-check", type=int, default=200)
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=0, help="tests only: first N test queries (disables the gate)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    checks = {}

    # ---------------------------------------------------------------- data
    corpus, queries = E.load_v2(a.data)
    test = queries[queries.split == a.split].reset_index(drop=True)
    masked_path = a.masked or os.path.join(a.data, "queries_masked.parquet")
    mq = pd.read_parquet(masked_path)
    mq = mq[mq.split == a.split] if "split" in mq else mq
    mt = mq.set_index("k")
    missing = set(test.k) - set(mt.index)
    assert not missing, f"{len(missing)} test queries missing from {masked_path}"
    if "query_orig" in mt:
        same = (test.k.map(mt["query_orig"]) == test["query"]).mean()
        checks["masked_file_orig_matches_queries_parquet"] = float(same)
        assert same == 1.0, f"query_orig in {masked_path} differs from queries.parquet on {1 - same:.2%} of test rows"
    test["query_masked"] = test.k.map(mt["query"])
    changed = (test.query_masked != test["query"]).mean()
    checks["n_test"] = int(len(test)); checks["n_test_with_primary"] = int(test.primary.notna().sum())
    checks["share_of_queries_changed_by_masking"] = float(changed)
    log(f"test queries {len(test)} ({checks['n_test_with_primary']} with a primary); masking changed {changed:.1%}")

    # recompute the masking for every test query and compare with the file (same function as mask_queries.py)
    from masked_eval import NAME_TOKEN, common_tokens, mask_brands
    name_of = dict(zip(corpus.k, corpus.device_name.fillna("")))
    common = common_tokens(corpus.device_name.fillna("").tolist())
    redo = [mask_brands(q, name_of.get(k, ""), [name_of.get(p, "") for p in pos], common)
            for q, k, pos in zip(test["query"], test.k, test.positives)]
    agree = float(np.mean([x == y for x, y in zip(redo, test.query_masked)]))
    checks["masking_recomputed_agreement"] = agree
    tok = [t.count(NAME_TOKEN) / max(1, len(t.split())) for t in test.query_masked]
    checks["median_share_of_words_masked"] = float(np.median(tok))
    log(f"masking recomputed here matches the file on {agree:.2%} of test queries; median {np.median(tok):.1%} of words masked")

    from masked_eval import applicants
    app = applicants(a.applicants or a.data)   # the folder holding openFDA's device-510k.json.zip
    assert app, f"device-510k.json.zip not found in {a.applicants or a.data}"
    test["other_company"] = other_company(test.k, test.primary, app)
    wp = test[test.primary.notna()]
    unk = np.array(unknown_applicant(wp.k, wp.primary, app))
    checks["other_company"] = {"different": int(wp.other_company.sum()), "same": int((~wp.other_company).sum()),
                               "of_which_unknown_applicant": int(unk.sum())}
    log(f"primary from another company: {checks['other_company']}")

    if a.limit:
        test = test.iloc[: a.limit].reset_index(drop=True)
    n_need = int(test.n_candidates.max())

    # ---------------------------------------------------------------- members
    ens = EN.Ensemble(a.data, a.emb, members=["tfidf", "f2llm", "splade", GEMMA], models=a.models,
                      device=a.device, tfidf_cache=a.tfidf_cache)
    kidx = ens.kidx
    # EmbeddingGemma-ft was embedded outside embed.py (manifest: max_len 1024, the model's own prompts, bf16 autocast);
    # load its encoder with exactly those settings so masked queries are encoded the way its corpus vectors were
    gs = ens.reps[GEMMA]["settings"]
    genc = embed.load_model(os.path.join(a.models, GEMMA), ens.device, max_len=gs["max_len"])
    assert genc.settings["prompts"] == gs["prompts"], (genc.settings["prompts"], gs["prompts"])
    if gs.get("autocast") == "bfloat16" and str(ens.device).startswith("cuda"):
        import torch
        plain_encode = genc.encode

        def bf16_encode(texts, side, batch=64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return plain_encode(texts, side, batch)
        genc.encode = bf16_encode
    ens._encoders[GEMMA] = genc
    checks["gemma_encoder"] = {"max_len": gs["max_len"], "prompts": gs["prompts"], "autocast": gs.get("autocast")}
    per_query = test[["k", "primary", "other_company"]].copy()
    tops = {"orig": {}, "masked": {}}

    def saved(m, stem):
        r = ens.reps[m]; rep = embed.load_rep(r["dir"], stem, r["kind"])
        ids = json.load(open(os.path.join(r["dir"], f"{stem}_ids.json")))
        full = queries[queries.split == a.split].k.tolist()
        assert ids == full, f"{m}: {stem} rows do not match the test queries"
        return EN._rows(rep, 0, a.limit) if a.limit else rep

    def min_cos(x, y):
        x = x.toarray() if hasattr(x, "toarray") else np.asarray(x); y = y.toarray() if hasattr(y, "toarray") else np.asarray(y)
        c = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)
        return float(c.min())

    # encoder parity: the models used for the masked text must reproduce the saved (gated) unmasked query vectors
    n_chk = min(a.gemma_check, len(test))
    checks["encoder_parity_min_cosine"] = {}
    for m in ("f2llm", "splade", "gemma"):
        name = GEMMA if m == "gemma" else m
        c = min_cos(ens.encode(name, test["query"].tolist()[:n_chk]), EN._rows(saved(name, f"queries_{a.split}"), 0, n_chk))
        checks["encoder_parity_min_cosine"][m] = c
        log(f"{m}: fresh vs saved unmasked query vectors on {n_chk} queries, min cosine {c:.5f}")
        assert c >= 0.999, f"{m}: this encoder does not reproduce the saved query vectors (min cosine {c})"

    for ps in ("orig", "masked"):
        texts = (test["query"] if ps == "orig" else test.query_masked).tolist()
        for m in MEMBERS:
            name = GEMMA if m == "gemma" else m
            t0 = time.time()
            if m == "tfidf":
                rep = ens.encode("tfidf", texts)
            elif ps == "orig":
                rep = saved(name, f"queries_{a.split}")
            else:
                rep = ens.encode(name, texts)
                if m == "gemma":   # the team's saved masked vectors, made from the same file: should agree
                    try:
                        c = min_cos(rep[:n_chk], saved(name, f"queries_{a.split}_masked")[:n_chk])
                        checks["gemma_saved_masked_vs_fresh_min_cosine"] = c
                        log(f"gemma: fresh vs saved masked query vectors, min cosine {c:.5f}")
                    except (FileNotFoundError, AssertionError) as e:
                        checks["gemma_saved_masked_vs_fresh_min_cosine"] = f"not compared: {e}"
            df, top = E.evaluate(ens.score_fn(name, rep, n_need), ens.corpus, test, f"{ps}:{m}")
            tops[ps][m] = top
            per_query[f"{ps}:{m}"] = primary_ranks(top, test.primary, kidx)
            for c in ("recall10", "hit1", "mrr"):
                per_query[f"{ps}:{m}:{c}"] = df[c].values
            log(f"[{ps}] {m}: primary Hit@10 {df.prim_hit10.mean():.4f} ({time.time() - t0:.0f}s)")
        for s, (mem, k, w) in SYSTEMS.items():
            df, top = E.evaluate(fuse(tops[ps], mem, ens.n, k, w), ens.corpus, test, f"{ps}:{s}")
            per_query[f"{ps}:{s}"] = primary_ranks(top, test.primary, kidx)
            for c in ("recall10", "hit1", "mrr"):
                per_query[f"{ps}:{s}:{c}"] = df[c].values
            log(f"[{ps}] {s}: primary Hit@10 {df.prim_hit10.mean():.4f}")
        if ps == "orig":
            exp = EXPECTED_ORIG[a.split]
            got = {s: float((per_query.loc[per_query.primary.notna(), f"orig:{s}"] <= 10).mean()) for s in exp}
            checks["orig_gate"] = {s: {"got": round(got[s], 4), "expected": v} for s, v in exp.items()}
            bad = {s: v for s, v in checks["orig_gate"].items() if abs(v["got"] - v["expected"]) > a.gate_tol}
            json.dump(checks, open(os.path.join(a.out, f"checks_{a.split}.json"), "w"), indent=1)
            if bad and not a.limit:
                raise SystemExit(f"GATE: unmasked test does not reproduce the paper: {bad}")
            log("gate: unmasked test reproduces the paper" + (" (skipped: --limit)" if a.limit else ""))

    systems = MEMBERS + list(SYSTEMS)
    per_query.to_csv(os.path.join(a.out, f"per_query_{a.split}.csv"), index=False)
    res = summarize(per_query, systems, ["orig", "masked"])
    res.to_csv(os.path.join(a.out, f"summary_{a.split}.csv"), index=False)
    json.dump(checks, open(os.path.join(a.out, f"checks_{a.split}.json"), "w"), indent=1)
    cols = ["pass", "system", "n", "hit1", "hit5", "hit10", "n_other_company", "hit10_other_company", "r10", "h1_any", "mrr_any"]
    print(res[cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
