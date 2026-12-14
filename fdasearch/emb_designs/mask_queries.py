"""Write the shared brand-masked query file (TESTS.md test 2b) so everyone scores on the same text.

Same masking as masked_eval.py: drop the subject's device-name prefix, then replace with [DEVICE] the brand words
(rare device-name words, words marked (R)/TM) of the subject and of every predicate it cites. Words found in 50+ corpus
device names (dental, x-ray, system...) are kept.

Output: OUT, with the same columns as queries.parquet for the chosen splits. `query` holds the masked text and
`query_orig` holds the original. The corpus is unchanged.

Usage (from fdasearch/emb_designs):
  python mask_queries.py --data V2 [--out V2/queries_masked.parquet] [--splits dev test]
"""
import argparse, os
import pandas as pd

from masked_eval import NAME_TOKEN, common_tokens, mask_brands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out")
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    a = ap.parse_args()
    out = a.out or os.path.join(a.data, "queries_masked.parquet")

    corpus = pd.read_parquet(os.path.join(a.data, "corpus.parquet"), columns=["k", "device_name"])
    q = pd.read_parquet(os.path.join(a.data, "queries.parquet"))
    q = q[q.split.isin(a.splits)].reset_index(drop=True)
    name_of = dict(zip(corpus.k, corpus.device_name.fillna("")))
    kset = set(corpus.k)
    common = common_tokens(corpus.device_name.fillna("").tolist())

    q["query_orig"] = q["query"]
    q["query"] = [mask_brands(t, name_of.get(k, ""), [name_of[p] for p in pos if p in kset], common)
                  for t, k, pos in zip(q.query_orig, q.k, q.positives)]
    q.to_parquet(out, index=False)

    share = q["query"].str.count(r"\[DEVICE\]") / q.query_orig.str.split().str.len()
    print(f"wrote {out}: {len(q)} queries {q.split.value_counts().to_dict()}; "
          f"median share of words masked {share.median():.3f}")


if __name__ == "__main__":
    main()
