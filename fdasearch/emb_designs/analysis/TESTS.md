# Tests log (Julianna)

Running log of checks run after PR #3. All on the **v2** bundle, **dev** split only; test untouched.
Primary metrics are over the 2,403 dev queries that have a primary predicate.

## 0. Reproduce PR #3 on dev (2026-12-12)

`python ensemble.py eval --data V2 --emb EMB --fusion tuned --splits dev` on Colab CPU.
Primary Hit@10: ensemble 82.73, TF-IDF 76.07, F2LLM 77.20, SPLADE 76.78. Matches the PR (SPLADE off by 0.08: CPU vs. GPU encoding).

## 1. Name-search ("Google-style") baseline (2026-12-13)

**Question.** Does the system beat what a user would do by hand: type the device name into the FDA database?

**Method.** [`name_search.py`](../name_search.py). Query = the subject's `device_name` only; documents = corpus
`device_name`s; TF-IDF (word 1–2-grams, sublinear tf); ties broken by most recent clearance. Scored with `evallib.evaluate`.

| Dev, primary predicate | Hit@1 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|
| Name search | 29.8 | 46.2 | 51.4 | 37.2 |
| TF-IDF, full text | 43.0 | – | 76.1 | 54.7 |
| Ensemble (tuned RRF) | 46.0 | – | 82.7 | 58.5 |

**Finding.** Name search misses the primary in 49% of cases; the ensemble in 17%. Name search works when the subject reuses
its predicate's name (e.g. "Orchid Safety Release Valve" → itself, rank 3) and fails when the predicate has an unrelated
brand ("QOCA image Smart RT Contouring System" → "AccuContour", rank 19,608). That is the first-time / cross-company case
the tool is for.

**Next.** Split by same vs. different manufacturer and first-time applicants.

Reproduce: `python name_search.py V2_DIR OUT_DIR` (≈30 s on a laptop CPU).
