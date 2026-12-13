# Tests log (Julianna)

Running log of checks run after PR #3. All on the **v2** bundle, **dev** split only; test untouched.
Primary metrics are over the 2,403 dev queries that have a primary predicate.

## Search methods used here

Common rules (all methods, `evallib.evaluate`): candidates = corpus devices cleared strictly before the subject, subject
excluded; ranked by score; primary metrics over dev queries with a primary in the corpus (2,403 of 2,445).

**v2 text.** Each device's `text` = device name + Indications for Use + Device Description (summary body if those sections
were not found), with K-numbers masked and sentences mentioning predicates, substantial equivalence, 510(k) or reference
devices dropped. A query's `query` is the subject's own `text`. The device name stays in, so a brand shared with the
predicate can leak (`leak_name`: predicate name of 12+ characters appears verbatim; 24% of queries).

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

## Worked examples: what each search returns (dev, 2026-12-13)

Same 5 random dev queries (seed 0). Cell = rank of the cited primary predicate (>100 = not in that method's top 100).
Ensemble re-checked at dev primary Hit@10 82.73 in the same run.

| Subject → primary (product code) | pc + recency | name search | TF-IDF | F2LLM | SPLADE | Ensemble |
|---|---|---|---|---|---|---|
| INNO SLA Mini Plus Implant → S-MINI Implant System (DZE) | >100 | 10 | 1 | 1 | 1 | 1 |
| Orchid Safety Release Valve → earlier Orchid Safety Release Valve (QOI) | 1 | 3 | 1 | 1 | 1 | 1 |
| QOCA Smart RT Contouring → AccuContour (QKB) | 27 | >100 | 13 | 3 | 11 | 6 |
| InVision 1.5 Surgical Theatre → IMRIS iMRI 3T V (LNH) | 68 | >100 | 2 | 5 | 2 | 2 |
| Grass MR Conditional Cup Electrodes → MR Conditional Cup/Webb Electrode (GXY) | 55 | 1 | 2 | 1 | 1 | 1 |

Top results, in short:
- **pc + recency** returns the right kind of device, newest first (e.g. the newest dental implants), with no way to tell which is the predicate.
- **Name search** returns look-alike names: the same brand (other INNO SLA systems, QOCA Smart CXR) or an unrelated device sharing a brand word ("INVISION Total Ankle").
- **Ensemble** finds renamed predicates (AccuContour, IMRIS) and the predicate inside a large same-code pool (S-MINI among dental implants). For QOCA it ranks AI-Rad Companion RT, a similar contouring tool, above the cited one.

## Dropped: device-name search

[`name_search.py`](../name_search.py) searched earlier device names with the subject's own name (dev primary Hit@10 51.4).
Dropped as a baseline: it only works when a company reuses its own brand name, and nobody new would type a brand they
don't know. With only the generic FDA device type as the query it reaches 4.9 Hit@10.
