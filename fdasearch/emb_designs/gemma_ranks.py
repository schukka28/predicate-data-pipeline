"""Score a fine-tuned EmbeddingGemma (sentence-transformers folder) on the masked dev queries, under the same evaluation
contract as everything else (evallib.evaluate), and save per-query primary ranks for error_analysis.py --extra.

Prompts and length as in Keyvan's notebook (fdasearch/notebooks/embeddinggemma_finetune_v2.ipynb, PR #8):
query "task: search result | query: ", document "title: none | text: ", max_seq_length from train_config.json or 1024.
Corpus vectors are cached in OUT/gemma_corpus.npy (the slow part: ~49k documents).

Usage (from fdasearch/emb_designs):
  python gemma_ranks.py --data V2 --model MODEL_DIR --out OUT [--max-len 1024] [--device cpu|mps|cuda] [--limit 50]
Then: python error_analysis.py buckets --out OUT --extra gemma=OUT/ranks_gemma.csv --a tfidf --b gemma
"""
import argparse, json, os
import numpy as np
import pandas as pd

import evallib as E
from masked_eval import applicants

QP, DP = "task: search result | query: ", "title: none | text: "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", default="out_errors")
    ap.add_argument("--masked"); ap.add_argument("--max-len", type=int); ap.add_argument("--device"); ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    os.makedirs(a.out, exist_ok=True)

    corpus, queries = E.load_v2(a.data)
    dev = queries[queries.split == "dev"].reset_index(drop=True)
    m = pd.read_parquet(a.masked or os.path.join(a.data, "queries_masked.parquet"), columns=["k", "query"]).set_index("k")["query"]
    assert set(dev.k) <= set(m.index), "masked file is missing dev queries"
    dev["query"] = dev.k.map(m)
    if a.limit:
        dev = dev.iloc[: a.limit].reset_index(drop=True)

    max_len = a.max_len
    cfg = os.path.join(a.model, "..", "train_config.json")
    if max_len is None and os.path.exists(cfg):
        max_len = json.load(open(cfg)).get("max_len")
    model = SentenceTransformer(a.model, device=a.device, trust_remote_code=True)
    model.max_seq_length = max_len or 1024
    print(f"model {a.model}, max_seq_length {model.max_seq_length}, device {model.device}", flush=True)

    cpath = os.path.join(a.out, "gemma_corpus.npy")
    if os.path.exists(cpath):
        D = np.load(cpath)
    else:
        D = model.encode([DP + t for t in corpus.text], batch_size=a.batch, normalize_embeddings=True,
                         show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
        np.save(cpath, D)
    Q = model.encode([QP + t for t in dev["query"]], batch_size=a.batch, normalize_embeddings=True,
                     convert_to_numpy=True).astype(np.float32)
    S = Q @ D.T
    df, top = E.evaluate(lambda qi: S[qi], corpus, dev, "gemma")
    kidx = {k: i for i, k in enumerate(corpus.k)}
    rank = [101 if not isinstance(p, str) else next((i + 1 for i, j in enumerate(top[qi]) if j == kidx[p]), 101)
            for qi, p in enumerate(dev.primary)]
    out = pd.DataFrame({"k": dev.k, "primary": dev.primary, "rank": rank})
    out.to_csv(os.path.join(a.out, "ranks_gemma.csv"), index=False)

    app = applicants(a.data) or {}
    d = out[out.primary.notna()].copy()
    d["other_company"] = [not (app.get(k, "") != "" and app.get(k) == app.get(p, "")) for k, p in zip(d.k, d.primary)]
    for name, g in [("all with a primary", d), ("predicate from another company", d[d.other_company])]:
        r = g["rank"]
        print(f"gemma, masked dev, {name} (n={len(g)}): primary Hit@1 {100 * (r <= 1).mean():.1f} / "
              f"Hit@5 {100 * (r <= 5).mean():.1f} / Hit@10 {100 * (r <= 10).mean():.1f}")
    print(f"any cited Hit@10 (all dev): {100 * df.hit10.mean():.1f}")


if __name__ == "__main__":
    main()
