# Tests log (Julianna)

Running log of checks run after PR #3. All on the **v2** bundle, **dev** split only; test untouched.
Primary metrics are over the 2,403 dev queries that have a primary predicate.

## 0. Reproduce PR #3 on dev (2026-12-12)

`python ensemble.py eval --data V2 --emb EMB --fusion tuned --splits dev` on Colab CPU.
Primary Hit@10: ensemble 82.73, TF-IDF 76.07, F2LLM 77.20, SPLADE 76.78. Matches the PR (SPLADE off by 0.08: CPU vs. GPU encoding).

## 1. Product code + recency baseline (2026-12-13)

**Question.** Does the system beat the manual workflow: a startup that knows its device type looks up the FDA product
code and browses the 510(k)s cleared under it, newest first?

**Method.** [`pc_recency.py`](../pc_recency.py). No text: earlier devices with the subject's product code, ranked by
clearance date (newest first). Scored with `evallib.evaluate`.

| Dev, primary predicate (n = 2,403) | Hit@1 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|
| Product code + recency | 4.1 | 16.2 | 26.8 | 11.2 |
| TF-IDF, full text | 43.0 | – | 76.1 | 54.7 |
| Ensemble (tuned RRF) | 46.0 | – | 82.7 | 58.5 |

**Finding.** The product code narrows ~40,000 earlier devices to a median of 101, but recency alone puts the primary in the
top 10 only 27% of the time (Hit@50 57.5). 11% of primaries sit under a different product code and are unreachable this
way. Reading the description is what closes the gap to 82.7.

Numbers from a run that kept same-code devices only; `pc_recency.py` ranks other codes after them, which can change only
queries with fewer than 10 same-code candidates. Reproduce: `python pc_recency.py V2_DIR OUT_DIR` (seconds).

## Dropped: device-name search

[`name_search.py`](../name_search.py) searched earlier device names with the subject's own name (dev primary Hit@10 51.4).
Dropped as a baseline: it only works when a company reuses its own brand name, and nobody new would type a brand they
don't know. With only the generic FDA device type as the query it reaches 4.9 Hit@10.
