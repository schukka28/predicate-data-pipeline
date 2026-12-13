"""'Google-style' baseline: rank earlier devices by how well their NAME matches the subject's name.

Usage (from fdasearch/emb_designs): python name_search.py V2_DIR [OUT_DIR]
Simulates typing a device name into the FDA 510(k) database. Scored on dev with evallib (same rules as every
other number: only devices cleared before the subject, subject excluded). See analysis/TESTS.md.
"""
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import evallib

corpus, queries = evallib.load_v2(sys.argv[1])
out_dir = sys.argv[2] if len(sys.argv) > 2 else "out"
dev = queries[queries.split == "dev"].reset_index(drop=True)
name_of = dict(zip(corpus.k, corpus.device_name.fillna("")))

vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
D = vec.fit_transform(corpus.device_name.fillna(""))   # one row per corpus device
Q = vec.transform([name_of[k] for k in dev.k])          # each dev subject's own name
recency = np.arange(len(corpus)) * 1e-9                 # corpus is date-sorted: newer = tiny bonus, breaks ties only


def scores(qi):
    return (D @ Q[qi].T).toarray().ravel() + recency


df, _ = evallib.evaluate(scores, corpus, dev, "name_tfidf", out_dir=out_dir)
print(evallib.summarize(df, "name_tfidf"))
