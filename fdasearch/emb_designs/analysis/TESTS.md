# Tests log (Julianna)

Running log of checks run after PR #3. All on the **v2** bundle, **dev** split only; test untouched.
Primary metrics are over the 2,403 dev queries that have a primary predicate.

## Terms

- **510(k)**: a premarket submission to the FDA. It clears a new medical device by showing it is "substantially
  equivalent" to a device already on the market.
- **Subject**: the device whose 510(k) we use as the query.
- **Predicate**: an earlier, already-cleared device that the subject claims equivalence to. A subject may cite several.
- **Primary predicate**: in v2, the first predicate K-number cited in the subject's summary (`predicates_all[0]`), counted
  only if that device is in the corpus and was cleared before the subject. Otherwise the query has no primary.
- **Any cited predicate**: any predicate the subject cites that is in the corpus and cleared before it (`positives`).
- **Reference device**: a device cited for support (e.g. a test method), not claimed as equivalent. It is excluded
  from the labels.
- **Applicant**: the company that submitted a 510(k), from the FDA 510(k) database (`device-510k.json.zip`).
- **Predicate from another company**: dev queries whose primary predicate was submitted by a different company than the subject. A new
  company has no earlier devices, so its predicate is always another company's. Companies are matched on applicant name
  after lower-casing and removing punctuation and suffixes such as Inc, LLC and GmbH (so subsidiaries or renamed companies
  count as different).
- **Hit@k**: the share of queries where the correct device is in the top k results. For primary metrics the correct device is the primary.
  For any cited, it is any cited predicate.
- **Predicate name in / not in query** (`leak_name`): whether a predicate's name (12+ characters) appears verbatim in the query.
- **Masked**: the query with brand words removed (test 2b).

## Search methods used here

Common rules (all methods, `evallib.evaluate`): candidates = corpus devices cleared strictly before the subject, subject
excluded; ranked by score; primary metrics over dev queries with a primary in the corpus (2,403 of 2,445).

**v2 text.** Each device's `text` = device name + Indications for Use + Device Description (summary body if those sections
were not found), with K-numbers masked and sentences mentioning predicates, substantial equivalence, 510(k) or reference
devices dropped. A query's `query` is the subject's own `text`. The device name stays in, so a brand shared with the
predicate can leak (`leak_name`: predicate name of 12+ characters appears verbatim; 24% of queries).

**Product code.** A three-character code the FDA assigns to each generic device type (e.g. `DZE` = endosseous dental
implant). Every 510(k) clearance is filed under one; a submitter picks it from the FDA classification database. Devices
under the same code share an intended use and technology type, so same-code devices are the natural predicate pool
(89% of dev primaries share the subject's code; median 101 earlier same-code devices per dev query).

| Method | Query | Searched | Score | Code |
|---|---|---|---|---|
| Product code + recency | subject's product code (no text) | earlier devices | same code first, then newest first | `pc_recency.py` |
| Device-name search (dropped) | subject's `device_name` | earlier devices' `device_name` | TF-IDF word 1–2-grams, sublinear tf; ties newest first | `name_search.py` |
| TF-IDF, full text | subject `query` | earlier devices' `text` | TF-IDF word 1–2-grams, sublinear tf, English stop words, min_df 2, max_df 0.5; cosine | `ensemble.py` / `runner.py` |
| F2LLM-ft | `query` + task instruction | `text`, first 1,024 tokens | fine-tuned F2LLM-v2-0.6B, one vector per text (last token); cosine | `embed.py`, `ensemble.py` |
| SPLADE-ft | `query` | `text`, 512-token windows max-pooled | fine-tuned sparse term weights over a 30k vocabulary; dot product | `embed.py`, `ensemble.py` |
| Ensemble (tuned RRF) | the three above | – | sum over members of w / (10 + rank), w = TF-IDF 1.1, F2LLM 1.0, SPLADE 0.6; top 100 per member | `ensemble.py --fusion tuned` |

## 0. Reproduce PR #3 on dev (2026-12-12)

`python ensemble.py eval --data V2 --emb EMB --fusion tuned --splits dev` on Colab CPU.
Primary Hit@10: ensemble 82.73, TF-IDF 76.07, F2LLM 77.20, SPLADE 76.78. Matches the PR (SPLADE off by 0.08: CPU vs. GPU encoding).

## 1. Product code + recency baseline (2026-12-13)

**Question.** Does the system beat the manual workflow: a startup that knows its device type looks up the FDA product
code and browses the 510(k)s cleared under it, newest first?

**Method.** [`pc_recency.py`](../pc_recency.py). No text: earlier devices with the subject's product code, ranked by
clearance date (newest first). Scored with `evallib.evaluate`.

| Dev | Primary Hit@1 | Primary Hit@5 | Primary Hit@10 | Any cited Hit@1 | Any cited Hit@10 |
|---|---|---|---|---|---|
| Product code + recency | 4.1 | 16.2 | 26.8 | 4.8 | 30.1 |
| TF-IDF, full text | 43.0 | – | 76.1 | 50.5 | 82.5 |
| Ensemble (tuned RRF) | 46.0 | 73.9 | 82.7 | 54.1 | 88.5 |

Primary: n = 2,403 dev queries with a primary. Any cited: n = 2,445; a hit if any predicate the subject cites is ranked there
(42% of dev subjects cite more than one). Both score only the submitter's own citations: other devices may be equally valid
predicates, so every number is a lower bound.

**Finding.** The product code narrows ~40,000 earlier devices to a median of 101, but recency alone puts the primary in the
top 10 only 27% of the time (Hit@50 57.5). 11% of primaries sit under a different product code and are unreachable this
way. Reading the description is what closes the gap to 82.7.

Numbers from a run that kept same-code devices only; `pc_recency.py` ranks other codes after them, which can change only
queries with fewer than 10 same-code candidates. Reproduce: `python pc_recency.py V2_DIR OUT_DIR` (seconds).

## 2. Masking: does the score survive without names in the query? (2026-12-13)

**In short.** Each dev query is a real 510(k)'s own description, and the correct answer is the predicate that submission
actually cited. Some queries contain brand names that give the answer away, so we mask those words and score the search
again. We look most closely at queries where the predicate belongs to a different company, because that is where
someone genuinely needs search. There, after masking, the ensemble finds the predicate in its top 10 for 68.5% of
queries (73.9% before masking); browsing by product code finds it for 21.8%.

**Question (TA).** v2 queries contain the device name, and 23% name the primary predicate verbatim (`leak_name`).
How much of the score is name matching?

**2a. Split by `leak_name`** (no re-encoding). Dev primary Hit@10:

| | Primary, predicate name not in query (1,849) | Primary, predicate name in query (554) | Any cited predicate, predicate name not in query (1,881) |
|---|---|---|---|
| Product code + recency | 25.6 | 30.7 | 28.3 |
| Ensemble | 80.2 | 91.3 | 85.5 |

**2b. Brand-masked queries** ([`masked_eval.py`](../masked_eval.py)): drop the device-name prefix, mask the subject's
brand words and the cited predicates' brand words, re-encode, re-score all methods. Words common in device names
(dental, x-ray, laser) are kept so the query still says what the device is (a first version over-masked them).
Short "heart monitor" queries: not run (cannot beat product-code browsing). Run: Colab T4, about 5 min.

Dev Hit@10, original → masked. Columns are subsets of dev queries; each cell is Hit@10 for that subset.

| | Primary, all queries | Any cited predicate, all queries | Primary, predicate name not in query | Primary, predicate name in query | Primary, predicate from another company |
|---|---|---|---|---|---|
| Product code + recency | 26.8 → 26.8 | 30.1 → 30.1 | 25.6 | 30.7 | 21.8 |
| TF-IDF | 76.1 → 72.5 | 82.5 → 78.9 | 73.3 → 69.5 | 85.4 → 82.5 | 65.6 → 62.5 |
| F2LLM | 77.2 → 70.3 | 84.1 → 77.4 | 73.7 → 67.8 | 89.0 → 78.5 | 65.5 → 61.2 |
| SPLADE | 76.8 → 70.0 | 83.1 → 76.7 | 73.4 → 67.2 | 88.1 → 79.4 | 64.0 → 59.7 |
| **Ensemble** | **82.7 → 77.4** | 88.5 → 83.4 | 80.2 → 74.6 | 91.3 → 86.6 | **73.9 → 68.5** |

- Masking costs the ensemble about 5 points. It is still about 3x product-code browsing.
- The fine-tuned embedders lose more (about 7) than TF-IDF (about 4), so they leaned on names more.
- **Headline = predicate from another company, masked**: ensemble 68.5 vs. 21.8 for product-code browsing. Queries where the
  company reuses its own device are not reported: that company does not need search.
- Masking check: median 3% of query words masked (max 32%). On 10 random queries it is imperfect both ways.
  Over-masked: some generic words that appear in a predicate's name (e.g. "thyroglobulin", "voice", "puncture").
  Missed: manufacturer names ("Southern Implants", "iCardio.ai") and short codes ("FLASH EVD").
  So the masked number is a rough estimate, not exact.

**Shared masked queries (standard from now on).** [`mask_queries.py`](../mask_queries.py) writes the same masked text for dev
and test to `gs://coms4705-510k-data-515500/v2/queries_masked.parquet`. It has the columns of `queries.parquet`, with `query`
masked and `query_orig` holding the original. The corpus is unchanged. All results from here on use masked queries. Written 2026-12-13: 7,357
queries (dev 2,445, test 4,912), median 3.2% of words masked (same as test 2b). Train is not included; training still
uses `queries.parquet`. To use it, swap the text in right after loading:

```python
m = pd.read_parquet("v2/queries_masked.parquet").set_index("k")["query"]
q["query"] = q.k.map(m).fillna(q["query"])   # dev/test masked, train unchanged
```

## 3. Primary-label audit, 100 random dev + 20 random train rows (2026-12-13, in progress)

**Question (TA).** Our answer key's primary predicate is chosen automatically (the first predicate K-number in the summary,
`predicates_all[0]`). How often is that the device the summary actually treats as its primary predicate? The milestone
checked only 12 random rows (11/12 correct).

**Method.** [`make_audit_sheet.py`](../make_audit_sheet.py) draws, with seed 4705, 100 rows from the 2,403 dev queries with a
primary (2024 decisions) and 20 rows from the train queries with a primary (2010–2023 decisions; older PDFs are more often
scanned, so their labels may be worse). Test (2025–26) is not sampled. Output:
[`results/label_audit_dev100_train20.csv`](results/label_audit_dev100_train20.csv): split, subject K-number, device name,
FDA summary PDF link (all 120 checked to open), labeled primary with its name and FDA database page, all cited predicates,
and blank `correct` (Y/N), `correct_k`, `note` columns. Rows alternate between reviewers (40 each).
A reviewer opens the PDF, finds the device the summary names as its primary predicate (or, if none is named, the one the
comparison is mainly against), and marks Y if it equals the labeled primary; otherwise N with the right K-number and a reason.
The 20 rows of the November hand check were not excluded (that file is not in the repo); a small overlap does not bias the estimate.

**Result.** Pending. Report dev and train separately: "primary labels correct in X of 100 dev rows (X%, 95% interval)
and Y of 20 train rows". Dev and test come from the same pipeline and similar recent PDFs, so dev stands in for test.

Reproduce: `python make_audit_sheet.py V2/queries.parquet V2/corpus.parquet out.csv` (seconds).

## Dropped: device-name search

[`name_search.py`](../name_search.py) searched earlier device names with the subject's own name (dev primary Hit@10 51.4).
Dropped as a baseline: it only works when a company reuses its own brand name, and nobody new would type a brand they
don't know. With only the generic FDA device type as the query it reaches 4.9 Hit@10.
