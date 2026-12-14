"""Manual-workflow baseline: browse the subject's product code, newest clearance first.

Usage (from fdasearch/emb_designs): python pc_recency.py V2_DIR [OUT_DIR]
Simulates a regulatory person who knows the device type, looks up its FDA product code and scans the 510(k)s cleared
under it, most recent first. Devices under other codes follow, also newest first. Scored on dev with evallib.
See analysis/TESTS.md.
"""
import json, os, sys
import numpy as np
import evallib

corpus, queries = evallib.load_v2(sys.argv[1])
out_dir = sys.argv[2] if len(sys.argv) > 2 else "out"
dev = queries[queries.split == "dev"].reset_index(drop=True)

pcs = corpus.product_code.values
recency = 0.5 * np.arange(len(corpus)) / len(corpus)   # corpus is date-sorted; < 1, so it never outranks a code match


def scores(qi):
    return (pcs == dev.product_code[qi]).astype(float) + recency


df, _ = evallib.evaluate(scores, corpus, dev, "pc_recency", out_dir=out_dir)
print(evallib.summarize(df, "pc_recency"))

ranks = json.load(open(os.path.join(out_dir, "ranks", "pc_recency.json")))
prim = np.array([v["primary"] for v in ranks.values() if v["primary"] is not None])
print(f"{len(prim)} dev queries with a primary")
for k in (1, 5, 10):
    print(f"primary Hit@{k}: {100 * (prim <= k).mean():.1f}")
pc_of = dict(zip(corpus.k, corpus.product_code))
d = dev[dev.primary.notna()]
print(f"primary under the subject's own product code: {100 * (d.primary.map(pc_of) == d.product_code).mean():.1f}%")
print(f"same-code candidate pool, median: {int(d.n_same_code_candidates.median())}")
