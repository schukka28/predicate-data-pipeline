"""Masking check on dev: re-score every method with brand information removed from the query.

  orig    the v2 query as is (device name + Indications for Use + Device Description); saved query vectors
  masked  the same text with the device-name prefix removed, the subject's own name and brand words masked
          (rare name tokens and words marked (R)/TM), and the cited predicates' brand words masked. Words common in
          device names (dental, x-ray, laser...) are kept, so the query still says what the device is.

Corpus, candidates and labels are unchanged. Methods: product code + recency, TF-IDF, F2LLM-ft, SPLADE-ft, tuned RRF.
Primary Hit@1/5/10 and any-cited Hit@10, overall and split by v2's `leak_name` flag (predicate named in the query) and,
if device-510k.json.zip is in V2, by same vs. different applicant (subject vs. primary).

Usage (from fdasearch/emb_designs):
  python masked_eval.py --data V2 --emb EMB --models MODELS --out OUT [--limit 50] [--device cpu|mps|cuda]
"""
import argparse, json, os, re, sys, time, zipfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evallib as E
import ensemble as EN
from leakage import NAME_TOKEN, distinctive_tokens

TM_WORD = re.compile(r"([A-Za-z0-9][A-Za-z0-9\-]*)\s*[®™]")


def common_tokens(device_names, min_names=50):
    """Ordinary device vocabulary: tokens found in at least `min_names` corpus device names (dental, x-ray, system...)."""
    df = {}
    for n in device_names:
        for t in set(re.findall(r"[a-z0-9][a-z0-9\-]+", re.sub(r"[™®©]", "", n or "").lower())):
            df[t] = df.get(t, 0) + 1
    return {t for t, c in df.items() if c >= min_names}


def brand_tokens(name, common):
    """Rare (brand-like) words of a device name: distinctive tokens (leakage.py) minus ordinary device vocabulary."""
    return {t for t in distinctive_tokens(name or "") if t not in common}


def mask_tokens(text, toks):
    for t in sorted(toks, key=len, reverse=True):
        text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", NAME_TOKEN, text, flags=re.I)
    return text


def mask_brands(query, own_name, gold_names, common):
    """Remove the device-name prefix; mask brand words (rare name tokens, words marked (R)/TM) of the subject and of its
    cited predicates. Generic words such as 'dental' or 'x-ray' stay, so the text still says what the device is."""
    text = query
    if own_name and text.lower().startswith(own_name.lower()):
        text = text[len(own_name):]
    toks = brand_tokens(own_name, common) | {m.lower() for m in TM_WORD.findall(query)}
    for g in gold_names:
        toks |= brand_tokens(g, common)
    toks -= common
    return mask_tokens(text, toks).strip()


def applicants(data_dir):
    """K-number -> normalised applicant name, from openFDA's device-510k.json.zip in data_dir if present, otherwise from
    corpus.parquet's `applicant` column (copied from that same export by build_dataset.py; identical names for every
    corpus device, and every subject and primary predicate is in the corpus)."""
    path = os.path.join(data_dir, "device-510k.json.zip")
    if os.path.exists(path):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".json"))
            recs = json.load(z.open(name))["results"]
    elif os.path.exists(os.path.join(data_dir, "corpus.parquet")):
        c = pd.read_parquet(os.path.join(data_dir, "corpus.parquet"), columns=["k", "applicant"])
        recs = [{"k_number": k, "applicant": a} for k, a in zip(c.k, c.applicant)]
    else:
        return None

    def norm(a):
        a = re.sub(r"[^a-z0-9 ]", " ", (a or "").lower())
        a = re.sub(r"\b(inc|llc|ltd|limited|co|corp|corporation|company|gmbh|ag|sa|spa|bv|plc|srl)\b", " ", a)
        return " ".join(a.split())
    return {r["k_number"]: norm(r.get("applicant")) for r in recs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--models")
    ap.add_argument("--out", default="out_masked"); ap.add_argument("--limit", type=int); ap.add_argument("--device")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    fz = EN.FUSION["tuned"]
    ens = EN.Ensemble(a.data, a.emb, models=a.models, device=a.device, rrf_k=fz["rrf_k"], weights=fz["weights"])
    _, queries = E.load_v2(a.data)
    raw = pd.read_parquet(os.path.join(a.data, "queries.parquet"), columns=["k", "leak_name"])
    dev = queries[queries.split == "dev"].reset_index(drop=True).merge(raw, on="k", how="left")
    if a.limit:
        dev = dev.iloc[: a.limit].reset_index(drop=True)
    dev["leak_name"] = dev.leak_name.fillna(False).astype(bool)
    name_of = dict(zip(ens.corpus.k, ens.corpus.device_name.fillna("")))

    common = common_tokens(ens.corpus.device_name.fillna("").tolist())
    masked = [mask_brands(q, name_of.get(k, ""), [name_of.get(p, "") for p in pos], common)
              for q, k, pos in zip(dev["query"], dev.k, dev.positives)]
    pd.DataFrame({"k": dev.k, "orig": dev["query"], "masked": masked}).to_csv(os.path.join(a.out, "queries_masked.csv"), index=False)
    print(f"dev queries: {len(dev)}; masked tokens per query (median): "
          f"{int(np.median([t.count(NAME_TOKEN) for t in masked]))}", flush=True)

    pcs = ens.corpus.product_code.values
    recency = 0.5 * np.arange(ens.n) / ens.n
    n_need = int(dev.n_candidates.max())
    per_query = dev[["k", "primary", "leak_name"]].copy()
    app = applicants(a.data)
    if app is not None:
        per_query["same_applicant"] = [isinstance(p, str) and app.get(k, "") != "" and app.get(k) == app.get(p)
                                       for k, p in zip(dev.k, dev.primary)]

    for tier in ("orig", "masked"):
        t0 = time.time(); tops, dfs = {}, {}
        dfs["pc_recency"], tops["pc_recency"] = E.evaluate(
            lambda qi: (pcs == dev.product_code[qi]).astype(float) + recency, ens.corpus, dev, "pc_recency")
        for m in ens.members:
            if tier == "orig" and m != "tfidf":
                rep = EN.embed.load_rep(ens.reps[m]["dir"], "queries_dev", ens.reps[m]["kind"])
                if a.limit:
                    rep = EN._rows(rep, 0, a.limit)
            else:
                rep = ens.encode(m, dev["query"].tolist() if tier == "orig" else masked)
            dfs[m], tops[m] = E.evaluate(ens.score_fn(m, rep, n_need), ens.corpus, dev, m)
            print(f"[{tier}] {m} done ({time.time() - t0:.0f}s)", flush=True)
        dfs["ensemble"], tops["ensemble"] = E.evaluate(ens.rrf_fn({m: tops[m] for m in ens.members}), ens.corpus, dev, "ensemble")
        for meth, top in tops.items():
            per_query[f"{tier}:{meth}"] = [
                (np.nan if not isinstance(p, str) else
                 next((i + 1 for i, j in enumerate(top[qi]) if j == ens.kidx[p]), 101))
                for qi, p in enumerate(dev.primary)]
            per_query[f"{tier}:{meth}:any10"] = dfs[meth].hit10.values

    per_query.to_csv(os.path.join(a.out, "per_query_dev.csv"), index=False)
    d = per_query[per_query.primary.notna()]
    subsets = [("all", d), ("predicate not named", d[~d.leak_name]), ("predicate named", d[d.leak_name])]
    if "same_applicant" in d:
        subsets += [("different applicant", d[~d.same_applicant]), ("same applicant", d[d.same_applicant])]
    rows = []
    for col in [c for c in d.columns if c.count(":") == 1]:
        tier, meth = col.split(":")
        for sname, g in subsets:
            r = g[col]
            rows.append(dict(tier=tier, method=meth, subset=sname, n=len(g), hit1=100 * (r <= 1).mean(),
                             hit5=100 * (r <= 5).mean(), hit10=100 * (r <= 10).mean()))
        rows.append(dict(tier=tier, method=meth, subset="any cited (all queries)", n=len(per_query),
                         hit10=100 * per_query[f"{col}:any10"].mean()))
    res = pd.DataFrame(rows).round(1)
    res.to_csv(os.path.join(a.out, "summary_dev.csv"), index=False)
    print(res.pivot_table(index=["tier", "method"], columns="subset", values="hit10").round(1).to_string())


if __name__ == "__main__":
    main()
